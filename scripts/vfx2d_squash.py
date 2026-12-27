#!/usr/bin/env python3
"""Squash and stretch a transparent RGBA sprite without changing its area.

A squash factor of 0.8 makes the drawing 0.8 times as tall and 1 / 0.8 = 1.25 times
as wide around a pivot, by default the ground under its feet. An optional lattice of
control points bends the drawing first. The mesh follows Catmull-Rom curves at its
vertices, including every control point.

Coordinates are pixels, X right and Y down; pixel (x, y) covers x to x + 1 and y to
y + 1. Only Pillow and the standard library are needed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile
import warnings

# The affine API can be imported without Pillow. The shared asset limits
# also depend on Pillow, so only load them when it is available.
try:
    from PIL import Image, ImageChops, __version__ as PILLOW_VERSION
except ModuleNotFoundError as exc:
    if exc.name != 'PIL':
        raise
    Image = None
else:
    if __package__:
        from .asset_contracts import MAX_SOURCE_BYTES, MAX_SOURCE_PIXELS
        from .atomic_publish import _rename_no_replace
    else:
        from asset_contracts import MAX_SOURCE_BYTES, MAX_SOURCE_PIXELS
        from atomic_publish import _rename_no_replace

MIN_FACTOR, MAX_FACTOR = .25, 4.
MAX_SHEAR = 2.
MAX_PADDING = 1024
MAX_LATTICE = 16                # control points per side
MAX_OFFSET = 10_000.            # pixels a control point may move
MAX_LATTICE_BYTES = 65_536
ALPHA_THRESHOLD = 16            # fainter rows do not count as the feet
AREA_TOLERANCE = .02
_BENT_PATCH = 8                 # preferred step in pixels before enforcing the cell budget
_MAX_BENT_CELLS = 32_768
_EDGE_EPSILON = 1e-9            # pixel tolerance for forward and inverse transforms


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a finite number')
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f'{name} must be a finite number') from None
    if not math.isfinite(result):
        raise ValueError(f'{name} must be a finite number')
    return result


def squash(image, squash_factor, *, shear_x=0, pivot_xy):
    """Return a transformed copy on the original RGBA canvas.

    Coordinates use pixel edges, x right and y down. The forward transform is
    x' = px + (x-px)/factor + shear_x*(y-py), y' = py + factor*(y-py).
    Thus the pivot remains fixed; place it on the bottom edge for ground
    contact. Bilinear inverse sampling uses premultiplied alpha. The canvas
    clips transformed content, and samples outside the source are transparent.
    The identity returns an exact copy, including invisible RGB bytes.
    For the command's lean direction, lattice and padding, use squash_with_summary().
    """
    factor = _finite(squash_factor, 'squash_factor')
    shear = _finite(shear_x, 'shear_x')
    if factor <= 0:
        raise ValueError('squash_factor must be positive')
    try:
        px, py = pivot_xy
    except (TypeError, ValueError):
        raise ValueError('pivot_xy must contain two finite coordinates') from None
    px, py = _finite(px, 'pivot x'), _finite(py, 'pivot y')
    if getattr(image, 'mode', None) != 'RGBA':
        raise ValueError('image must be RGBA')
    if factor == 1 and shear == 0:
        return image.copy()
    try:
        coefficients = (factor, -shear, px - factor * px + shear * py,
                        0, 1 / factor, py - py / factor)
    except OverflowError:
        raise ValueError('transform coefficients must be finite') from None
    if not all(math.isfinite(c) for c in coefficients):
        raise ValueError('transform coefficients must be finite')
    return image.convert('RGBa').transform(
        image.size, Image.Transform.AFFINE, coefficients,
        resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0, 0)
    ).convert('RGBA')


def _number(value, low, high, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f'{label} must be a number from {low:g} to {high:g}')
    return float(value)


def _offsets(lattice):
    """Check a lattice: rows from top to bottom, each a list of [dx, dy] from left to right."""
    sides = range(2, MAX_LATTICE + 1)
    if (not isinstance(lattice, (list, tuple)) or len(lattice) not in sides
            or any(not isinstance(row, (list, tuple)) or len(row) not in sides for row in lattice)
            or len({len(row) for row in lattice}) != 1):
        raise ValueError(f'a lattice is 2 to {MAX_LATTICE} rows of 2 to {MAX_LATTICE} points, all rows the same length')
    if any(not isinstance(point, (list, tuple)) or len(point) != 2 for row in lattice for point in row):
        raise ValueError('each lattice point is a pair: pixels to the right, pixels down')
    return [[tuple(_number(value, -MAX_OFFSET, MAX_OFFSET, 'a lattice offset') for value in point) for point in row]
            for row in lattice]


def _spline(count, position):
    """Weight of each of count evenly spaced points at position 0 to 1 on the curve through them."""
    place = position * (count - 1)
    first = min(int(place), count - 2)
    t = place - first
    weights = [0.] * count
    for index, weight in enumerate(((-t + 2 * t ** 2 - t ** 3) / 2, (2 - 5 * t ** 2 + 3 * t ** 3) / 2,
                                    (t + 4 * t ** 2 - 3 * t ** 3) / 2, (t ** 3 - t ** 2) / 2), first - 1):
        # The curve needs one point beyond each end; continue the last two in a straight line.
        if index < 0:
            weights[0] += 2 * weight
            weights[1] -= weight
        elif index == count:
            weights[-1] += 2 * weight
            weights[-2] -= weight
        else:
            weights[index] += weight
    return weights


def _lines(low, high, step, intervals=1):
    lines = set(range(low, high, step))
    lines.update(low + (high - low) * index / intervals for index in range(1, intervals))
    return [*sorted(lines), high]


def _mesh_lines(box, offsets):
    """Choose a step along each axis and bound the mesh before allocating it."""
    if offsets is None:
        return [box[0], box[2]], [box[1], box[3]]
    lengths = [box[2] - box[0], box[3] - box[1]]
    intervals = [len(offsets[0]) - 1, len(offsets) - 1]
    steps = [max(1, min(_BENT_PATCH, length // (4 * count))) for length, count in zip(lengths, intervals)]
    # Reserve a line for every interior control point, even if one already lies on a step.
    extra = [count - 1 for count in intervals]
    cells = [math.ceil(length / step) + added for length, step, added in zip(lengths, steps, extra)]
    while math.prod(cells) > _MAX_BENT_CELLS:
        # Coarsen the denser axis first, keeping its control points in place.
        axis = 0 if cells[0] >= cells[1] else 1
        limit = max(math.isqrt(_MAX_BENT_CELLS), _MAX_BENT_CELLS // cells[1 - axis])
        steps[axis] = math.ceil(lengths[axis] / (limit - extra[axis]))
        cells[axis] = math.ceil(lengths[axis] / steps[axis]) + extra[axis]
    return tuple(_lines(box[axis], box[axis + 2], steps[axis], intervals[axis]) for axis in (0, 1))


def _bend(xs, ys, offsets):
    """Move every crossing of the grid lines xs and ys by the lattice, which spans the whole grid."""
    across = [_spline(len(offsets[0]), (x - xs[0]) / (xs[-1] - xs[0])) for x in xs]
    down = [_spline(len(offsets), (y - ys[0]) / (ys[-1] - ys[0])) for y in ys]
    grid = []
    for y, rows in zip(ys, down):
        line = [[math.fsum(weight * row[column][axis] for weight, row in zip(rows, offsets)) for axis in (0, 1)]
                for column in range(len(offsets[0]))]
        grid.append([tuple(at + math.fsum(weight * point[axis] for weight, point in zip(columns, line))
                           for axis, at in ((0, x), (1, y))) for x, columns in zip(xs, across)])
    return grid


def _triangles(grid, row, column):
    """The two halves of a grid cell: (corner, end along X, end along Y, direction)."""
    top, bottom = grid[row], grid[row + 1]
    return ((top[column], top[column + 1], bottom[column], 1), (bottom[column + 1], bottom[column], top[column + 1], -1))


def _cross(corner, right, below):
    """Twice the area of a triangle; negative once it is turned over."""
    return ((right[0] - corner[0]) * (below[1] - corner[1]) - (right[1] - corner[1]) * (below[0] - corner[0]))


def _pixel_box(cell):
    """The integer crop containing every pixel touched by a mesh cell."""
    left, top, right, bottom = cell
    return math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)


def _triangle_ink(alpha, cell):
    """Integrate source alpha over the two triangles of a possibly fractional cell."""
    left, top, right, bottom = cell
    width, height = right - left, bottom - top
    pixel_left, pixel_top, pixel_right, pixel_bottom = _pixel_box(cell)
    patch = alpha.crop((pixel_left, pixel_top, pixel_right, pixel_bottom))
    min_alpha, max_alpha = patch.getextrema()
    if min_alpha == max_alpha:
        half = min_alpha * width * height / 2
        return half, half

    total, first = 0., 0.
    pixels = patch.tobytes()
    for y in range(pixel_top, pixel_bottom):
        y0, y1 = max(top, y), min(bottom, y + 1)
        row_height = y1 - y0
        # The diagonal runs from top right to bottom left. Track its X at both row edges.
        upper = width * (bottom - y0) / height
        lower = width * (bottom - y1) / height
        start = (y - pixel_top) * patch.width
        for x, opacity in enumerate(pixels[start:start + patch.width], pixel_left):
            if not opacity:
                continue
            x0, x1 = max(left, x) - left, min(right, x + 1) - left
            pixel_width = x1 - x0
            ink = opacity * pixel_width * row_height
            total += ink
            if x1 <= lower:
                first += ink
            elif x0 < upper:
                # Across this row, coverage is a full-width strip followed by a ramp.
                wide = min(pixel_width, upper - x0)
                narrow = max(0., lower - x0)
                covered = pixel_width * max(0., upper - x1) + (wide - narrow) * (wide + narrow) / 2
                first += opacity * row_height * covered / (upper - lower)
    return first, total - first


def _snap_edge(value):
    """Snap roundoff at integer edges, including cancellation of large pivot terms."""
    nearest = round(value)
    return nearest if abs(value - nearest) <= max(_EDGE_EPSILON, 4 * math.ulp(value)) else value


def _bounds(points):
    """Round outward without storing all the transformed points."""
    points = iter(points)
    left, top = right, bottom = next(points)
    for x, y in points:
        left, top = min(left, x), min(top, y)
        right, bottom = max(right, x), max(bottom, y)
    return _pixel_box(map(_snap_edge, (left, top, right, bottom)))


def _row_corners(alpha, transform):
    """Under one affine transform only the outer ends of each occupied row matter."""
    pixels = alpha.tobytes()
    for y in range(alpha.height):
        row = pixels[y * alpha.width:(y + 1) * alpha.width]
        right = len(row.rstrip(b'\0'))
        if right:
            left = alpha.width - len(row.lstrip(b'\0'))
            for edge in (y, y + 1):
                yield transform(left, edge)
                yield transform(right, edge)


def _bent_corners(alpha, xs, ys, grid, inked):
    """Map occupied runs through the two affine triangles of each cell."""
    for row, column in inked:
        left, right = xs[column:column + 2]
        top, bottom = ys[row:row + 2]
        width, height = right - left, bottom - top
        a, b = grid[row][column:column + 2]
        c, d = grid[row + 1][column:column + 2]
        crop = _pixel_box((left, top, right, bottom))
        patch = alpha.crop(crop)
        if patch.getextrema()[0]:
            yield from (a, b, c, d)
            continue
        pixels = patch.tobytes()
        for j in range(patch.height):
            y = crop[1] + j
            v0, v1 = max(0., (y - top) / height), min(1., (y + 1 - top) / height)
            for run in re.finditer(rb'[^\0]+', pixels[j * patch.width:(j + 1) * patch.width]):
                u0 = max(0., (crop[0] + run.start() - left) / width)
                u1 = min(1., (crop[0] + run.end() - left) / width)
                # Extrema occur at rectangle corners or where the shared diagonal
                # u + v = 1 enters and leaves the rectangle.
                for u in (u0, u1):
                    for v in (v0, v1):
                        if u + v <= 1:
                            yield tuple(a[i] + u * (b[i] - a[i]) + v * (c[i] - a[i]) for i in (0, 1))
                        else:
                            yield tuple(d[i] + (1 - u) * (c[i] - d[i]) + (1 - v) * (b[i] - d[i]) for i in (0, 1))
                start, end = max(u0, 1 - v1), min(u1, 1 - v0)
                if start <= end:
                    for u in (start, end):
                        yield tuple(c[i] + u * (b[i] - c[i]) for i in (0, 1))


def _sample(image, size, u, v):
    # A perspective transform with zero perspective terms keeps double precision.
    # Pillow's fixed-point affine sampler can round across a pixel boundary.
    # A tie belongs to the pixel on the right or below. Account for cancellation
    # in the inverse map just as for the forward bounds.
    mapping = (*u[:2], u[2] + _EDGE_EPSILON, *v[:2], v[2] + _EDGE_EPSILON, 0, 0)
    return image.transform(size, Image.Transform.PERSPECTIVE, mapping, Image.Resampling.NEAREST)


def _triangle_mask(unit, size, u, v):
    """Keep sample centers with barycentric coordinates u, v, 1-u-v all nonnegative."""
    # Allow roundoff on shared edges. A wider outline would extrapolate one
    # triangle's mapping into the other half of a bent cell.
    margin = 1e-9

    def inside(a, b, c):
        return a / (1 + 2 * margin), b / (1 + 2 * margin), (c + margin) / (1 + 2 * margin)

    def mask(first, second):
        return unit.transform(size, Image.Transform.PERSPECTIVE, (*first, *second, 0, 0), Image.Resampling.NEAREST)

    cell = mask(inside(*u), inside(*v))
    diagonal = inside(u[0] + v[0], u[1] + v[1], u[2] + v[2])
    return ImageChops.logical_and(cell, mask(diagonal, (0, 0, 0)))


def _draw(source, box, xs, ys, grid, inked, extent, detail, *, bent):
    """Draw every inked cell at its new place, detail samples per pixel along each axis."""
    left, top, right, bottom = extent
    canvas_size = (right - left) * detail, (bottom - top) * detail
    if not bent:
        # One affine map covers the entire drawing, including any transparent corners.
        (x, y), (end_x, _) = grid[0]
        bottom_x, end_y = grid[1][0]
        sx, sy = source.width / (end_x - x), source.height / (end_y - y)
        skew = (x - bottom_x) / (end_y - y)
        canvas = _sample(source, canvas_size,
                         (sx / detail, sx * skew / detail, sx * (left - x + skew * (top - y))),
                         (0, sy / detail, sy * (top - y)))
        return (canvas.reduce(detail) if detail > 1 else canvas).convert('RGBA')

    canvas = Image.new('RGBa', canvas_size)
    if source.width > source.height:
        # Finish each cross section before drawing the next one along the long axis.
        inked.sort(key=lambda cell: (cell[1], cell[0]))
    keep_if_zero = [255] + [0] * 255
    unit = Image.new('1', (1, 1), 1)
    for row, column in inked:
        width, height = xs[column + 1] - xs[column], ys[row + 1] - ys[row]
        for corner, along, below, way in _triangles(grid, row, column):
            points = [((x - left) * detail, (y - top) * detail) for x, y in (corner, along, below)]
            # Refined bounds can exclude large transparent parts of a triangle.
            x0, y0, x1, y1 = _bounds(points)
            start = max(0, x0), max(0, y0)
            size = min(canvas.width, x1) - start[0], min(canvas.height, y1) - start[1]
            if min(size) <= 0:
                continue
            (x, y), (ax, ay), (bx, by) = [(u - start[0], v - start[1]) for u, v in points]
            ax, ay, bx, by, twice = ax - x, ay - y, bx - x, by - y, _cross(*points)
            # Map destination samples back to coordinates along the two triangle edges.
            u = by / twice, -bx / twice, (bx * y - by * x) / twice
            v = -ay / twice, ax / twice, (ay * x - ax * y) / twice
            mask = _triangle_mask(unit, size, u, v)
            opposite = 1 if way < 0 else 0
            origin_x = xs[column + opposite] - box[0]
            origin_y = ys[row + opposite] - box[1]
            piece = _sample(source, size,
                            (way * width * u[0], way * width * u[1], origin_x + way * width * u[2]),
                            (way * height * v[0], way * height * v[1], origin_y + way * height * v[2]))
            previous = canvas.crop((*start, start[0] + size[0], start[1] + size[1]))
            # Subtract clips at zero, so the incoming sample wins when it is at least as opaque.
            alpha_loss = ImageChops.subtract(previous.getchannel('a'), piece.getchannel('a'))
            mask = ImageChops.logical_and(mask, alpha_loss.point(keep_if_zero, '1'))
            canvas.paste(piece, start, mask)
    return (canvas.reduce(detail) if detail > 1 else canvas).convert('RGBA')


def _baseline(alpha):
    """The lower edge of the lowest row that is more than a faint trace."""
    box = alpha.point([0] * ALPHA_THRESHOLD + [255] * (256 - ALPHA_THRESHOLD)).getbbox()
    return box and box[3]


def squash_with_summary(image, squash_factor=1., *, shear_x=0., pivot_xy=None, lattice=None, padding=0):
    """Return (RGBA image, summary).

    squash_factor scales the height, and its inverse the width. shear_x moves a point
    to the right by that many pixels for each pixel it ends up above the pivot.
    lattice holds the offset of each control point; the points are spread evenly over
    the bounds of the drawing. padding adds clear pixels on every side of the canvas.
    """
    if Image is None:
        raise ValueError('Pillow is required to render a sprite')
    factor = _number(squash_factor, MIN_FACTOR, MAX_FACTOR, 'squash_factor')
    shear = _number(shear_x, -MAX_SHEAR, MAX_SHEAR, 'shear_x')
    if type(padding) is not int or not 0 <= padding <= MAX_PADDING:
        raise ValueError(f'padding must be an integer from 0 to {MAX_PADDING}')
    offsets = None if lattice is None else _offsets(lattice)
    if (image.width + 2 * padding) * (image.height + 2 * padding) > MAX_SOURCE_PIXELS:
        raise ValueError(f'canvas exceeds {MAX_SOURCE_PIXELS} pixels')
    image = image.convert('RGBA')
    alpha = image.getchannel('A')
    box, ground = alpha.getbbox(), _baseline(alpha)
    if ground is None:
        raise ValueError(f'nothing to squash: no pixel reaches alpha {ALPHA_THRESHOLD}')
    if pivot_xy is None:
        # Averaging the rows leaves the drawing's weight in each column.
        weights = [sum(alpha.crop((x, 0, x + 1, image.height)).tobytes()) for x in range(box[0], box[2])]
        pivot = math.fsum((x + .5) * weight for x, weight in enumerate(weights, box[0])) / sum(weights), float(ground)
    elif not isinstance(pivot_xy, (list, tuple)) or len(pivot_xy) != 2:
        raise ValueError('pivot_xy must be an X and a Y')
    else:
        pivot = tuple(_number(value, 0, side, f'pivot {axis}') for value, side, axis in zip(pivot_xy, image.size, 'XY'))

    xs, ys = _mesh_lines(box, offsets)
    grid = _bend(xs, ys, offsets) if offsets else [[(x, y) for x in xs] for y in ys]
    inked, bent_area = [], []
    for row in range(len(ys) - 1):
        for column in range(len(xs) - 1):
            cell = (xs[column], ys[row], xs[column + 1], ys[row + 1])
            size = (cell[2] - cell[0]) * (cell[3] - cell[1])
            halves = [_cross(*half[:3]) for half in _triangles(grid, row, column)]
            if min(halves) < .01 * size:
                raise ValueError('the lattice folds the drawing over or flattens it; move its points less')
            if offsets is None:
                inked.append((row, column))  # the single cell covers the nonzero-alpha bounds
            else:
                ink = _triangle_ink(alpha, cell)
                if not any(ink):
                    continue
                inked.append((row, column))
                bent_area.append(math.fsum(coverage * twice for coverage, twice in zip(ink, halves)) / size)
    # Correct for the bend's effect on area by scaling only the width of the bent drawing.
    area = sum(alpha.tobytes())
    wide = area / math.fsum(bent_area) / factor if offsets else 1 / factor

    def transform(x, y):
        return (pivot[0] + (x - pivot[0]) * wide - shear * factor * (y - pivot[1]),
                pivot[1] + (y - pivot[1]) * factor)

    grid = [[transform(x, y) for x, y in line] for line in grid]
    corners = (grid[row + down][column + right] for row, column in inked for down in (0, 1) for right in (0, 1))
    left, top, right, bottom = _bounds(corners)
    width, height = right - left, bottom - top
    if width * height > MAX_SOURCE_PIXELS:
        # Clear corners can move far beyond the ink. Refine before allocating the render buffer.
        points = _bent_corners(alpha, xs, ys, grid, inked) if offsets else _row_corners(alpha, transform)
        left, top, right, bottom = _bounds(points)
        width, height = right - left, bottom - top
    if width * height > MAX_SOURCE_PIXELS:
        raise ValueError(f'the result would cover more than {MAX_SOURCE_PIXELS} pixels')
    # Keep the rounding margin only when it fits the render budget. The rounded
    # bounds already contain the ink, even on a one-pixel-wide canvas.
    margin = 1 if (width + 2) * (height + 2) <= MAX_SOURCE_PIXELS else 0
    extent = (left - margin, top - margin, right + margin, bottom + margin)
    pixels = (width + 2 * margin) * (height + 2 * margin)
    hard = not any(alpha.histogram()[1:255])
    drawn = _draw(image.crop(box).convert('RGBa'), box, xs, ys, grid, inked, extent,
                  1 if hard else 8 if pixels <= MAX_SOURCE_PIXELS // 4 else 4, bent=offsets is not None)
    inside = drawn.getbbox()
    if inside is None:
        raise ValueError('nothing is left of the drawing; its lines are too thin for this change')
    left, top = extent[:2]
    reach = max(-left - inside[0], -top - inside[1], left + inside[2] - image.width, top + inside[3] - image.height)
    if reach > padding:
        raise ValueError(f'the result would be cut off at the edge of the canvas; it needs a padding of {reach}')
    result = Image.new('RGBA', (image.width + 2 * padding, image.height + 2 * padding))
    result.paste(drawn, (left + padding, top + padding))
    after, new_ground = sum(result.getchannel('A').tobytes()), _baseline(result.getchannel('A'))
    lowest = None if new_ground is None else new_ground - padding
    warnings = []
    if abs(after / area - 1) > AREA_TOLERANCE:
        warnings.append(f'the area changed by {100 * (after / area - 1):+.1f}%: small or thin shapes round to whole pixels, '
                        'and a strongly bent drawing can cover itself')
    if pivot_xy is None and lowest != ground:
        warnings.append('the lowest row of the drawing moved: the lattice moves it, or it is too thin for this change')
    return result, {
        'squash_factor': factor, 'width_factor': wide, 'shear_x': shear, 'pivot_xy': list(pivot), 'lattice': lattice,
        'padding': padding, 'edges': 'hard' if hard else 'antialiased',
        'area_px': [round(area / 255, 3), round(after / 255, 3)],
        'baseline_y': [ground, lowest], 'warnings': warnings}


def _read(path, limit, label):
    path = Path(path)
    if not path.is_file():    # a pipe or device has no size to check
        raise ValueError(f'{path.name}: not a regular file')
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f'{path.name}: {label} exceeds {limit} bytes')
    return data


def _load(path):
    data, name = _read(path, MAX_SOURCE_BYTES, 'file'), Path(path).name
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            warnings.simplefilter('error', UserWarning)
            with Image.open(io.BytesIO(data), formats=('PNG', 'WEBP')) as opened:
                if getattr(opened, 'n_frames', 1) != 1:
                    raise ValueError('animated files are not single drawings')
                if opened.width * opened.height > MAX_SOURCE_PIXELS:
                    raise ValueError(f'drawing exceeds {MAX_SOURCE_PIXELS} pixels')
                if opened.mode.startswith('I'):
                    raise ValueError('16-bit grayscale is not supported; save the drawing as 8-bit RGBA')
                image = opened.convert('RGBA')
    except Image.UnidentifiedImageError:
        raise ValueError(f'{name}: not a readable PNG or WebP drawing') from None
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        raise ValueError(f'{name}: drawing exceeds {MAX_SOURCE_PIXELS} pixels') from None
    except (ValueError, OSError, SyntaxError, EOFError, IndexError, struct.error, UserWarning) as exc:
        raise ValueError(f'{name}: {exc}') from exc
    return image, hashlib.sha256(data).hexdigest()


def load_lattice(path):
    """Read {"schema_version": 1, "offsets": [...]} and return the offsets, which squash_with_summary() checks."""
    data, name = _read(path, MAX_LATTICE_BYTES, 'lattice'), Path(path).name

    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError('duplicate lattice field')
        return fields

    try:
        value = json.loads(data, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        raise ValueError(f'{name}: not readable JSON') from None
    if not isinstance(value, dict) or set(value) != {'schema_version', 'offsets'}:
        raise ValueError(f'{name}: a lattice file holds schema_version and offsets, nothing else')
    if type(value['schema_version']) is not int or value['schema_version'] != 1:
        raise ValueError(f'{name}: schema_version must be 1')
    if not isinstance(value['offsets'], list):
        raise ValueError(f'{name}: offsets must be an array of lattice rows')
    return value['offsets']


def write_squash(source, destination, squash_factor=1., **options):
    """Write sprite.png and squash.json into a new folder, or nothing, and return the record."""
    if Image is None:
        raise ValueError('Pillow is required to render a sprite')
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError(f'output already exists: {destination.name}; choose a new folder')
    image, source_hash = _load(source)
    result, summary = squash_with_summary(image, squash_factor, **options)
    encoded = io.BytesIO()
    result.save(encoded, format='PNG')
    record = {'schema_version': 1, 'kind': 'vfx2d-squash', 'source_sha256': source_hash, **summary,
              'pillow': PILLOW_VERSION,
              'image': {'path': 'sprite.png', 'size': list(result.size),
                        'sha256': hashlib.sha256(encoded.getvalue()).hexdigest(),
                        'pixels_sha256': hashlib.sha256(result.tobytes()).hexdigest()}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    holder = Path(tempfile.mkdtemp(prefix='.vfx2d-', dir=destination.parent))
    try:
        stage = holder / 'payload'
        stage.mkdir()
        (stage / 'sprite.png').write_bytes(encoded.getvalue())
        (stage / 'squash.json').write_bytes((json.dumps(record, indent=2) + '\n').encode('utf-8'))
        _rename_no_replace(stage, destination)
    finally:
        shutil.rmtree(holder, ignore_errors=True)
    return record


def _pivot(text):
    if Image is None:
        raise argparse.ArgumentTypeError('Pillow is required to render a sprite')
    digits = len(str(MAX_SOURCE_PIXELS))
    coordinate = rf'([0-9]{{1,{digits}}}(?:\.[0-9]{{1,9}})?)'
    match = re.fullmatch(rf'{coordinate},{coordinate}', text)
    if not match:
        raise argparse.ArgumentTypeError('write the pivot as X,Y in pixels, for example 96,203')
    return float(match[1]), float(match[2])


def main(argv=None):
    parser = argparse.ArgumentParser(description='Squash or stretch a transparent sprite without changing its area.')
    parser.add_argument('--input', required=True, help='transparent PNG or WebP drawing; it is never changed')
    parser.add_argument('--output', required=True, help='new folder for sprite.png and squash.json')
    parser.add_argument('--squash-factor', type=float, default=1., metavar='F',
                        help='new height as a share of the old, 0.25 to 4; the width becomes 1/F (default: 1)')
    parser.add_argument('--shear-x', type=float, default=0., metavar='S',
                        help='pixels to the right per pixel above the pivot, -2 to 2 (default: 0)')
    parser.add_argument('--pivot', type=_pivot, metavar='X,Y',
                        help='fixed point for scaling and leaning (default: under the middle of the drawing, at its lowest row)')
    parser.add_argument('--lattice', metavar='FILE', help='JSON file with control point offsets that bend the drawing first')
    parser.add_argument('--padding', type=int, default=0, metavar='N', help='clear pixels to add on every side (default: 0)')
    args = parser.parse_args(argv)
    try:
        record = write_squash(args.input, args.output, args.squash_factor, shear_x=args.shear_x, pivot_xy=args.pivot,
                              lattice=None if args.lattice is None else load_lattice(args.lattice), padding=args.padding)
    except (ValueError, OSError) as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({'ok': True, **record}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
