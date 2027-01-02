"""Register supplied Pillow artwork to one face of a flat FEFCO 0201 blank."""

from collections.abc import Mapping
from dataclasses import dataclass
import math

from PIL import Image

if __package__:
    from .asset_contracts import MAX_SOURCE_PIXELS
    from .packaging_fold3d import evaluate_panels
    from .packaging_planar import validate_layout
else:
    from asset_contracts import MAX_SOURCE_PIXELS
    from packaging_fold3d import evaluate_panels
    from packaging_planar import validate_layout


MAX_SIDE = 16_384
MAX_SHEET_PIXELS = 32_000_000
# Match the precision of sheet coordinates for bleed limits and cut ties.
_PIXEL_EPSILON = 1e-9
_TURNS = {0: None, 90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180,
          270: Image.Transpose.ROTATE_90}


def _check_side(side):
    if side not in ('outside', 'inside'):
        raise ValueError('side must be outside or inside')


def rotation_for_up(spec, panel, angles, up, *, side='outside'):
    """Return the clockwise print rotation that points up in a sampled fold.

    Angles are signed radians about the original directed hinges. The desired
    world-space vector must align with a panel axis at the sampled pose.
    """
    _check_side(side)
    tree = spec['panel_tree']
    if panel not in tree or panel not in spec['panels']:
        raise ValueError(f'unknown panel {panel!r}')
    # Transform the sheet origin, right and up with this panel's entire chain.
    # This works for tapered panels too, whose top edge is not sheet-horizontal.
    probe = dict(tree[panel], vertices=((0, 0), (1, 0), (0, -1)))
    origin, right, top = evaluate_panels({**tree, panel: probe}, angles, unit_scale=1)[panel]
    try:
        x, y, z = up
        vector = (float(x), float(y), float(z))
        length = math.hypot(*vector)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('up must be a finite three-vector') from exc
    if not 0 < length < math.inf:
        raise ValueError('up must be finite and nonzero')
    target = tuple(v / length for v in vector)
    for degrees, point in ((0, top), (90, right), (180, top), (270, right)):
        sign = 1 if degrees < 180 else -1
        axis = tuple(sign * (p - o) for p, o in zip(point, origin))
        if math.dist(axis, target) < 1e-8:
            return degrees if side == 'outside' else -degrees % 360
    raise ValueError('up does not align with a folded panel axis')


def _number(value):
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError('sheet dimensions and scale must be finite numbers')


def _check_size(size, limit):
    w, h = size
    if not (0 < w <= MAX_SIDE and 0 < h <= MAX_SIDE and w * h <= limit):
        raise ValueError(f'image must fit {MAX_SIDE} per side and {limit} pixels')


def _start(edge):
    """Index of the first pixel whose center reaches this sheet coordinate."""
    return math.ceil(edge - .5)


@dataclass
class _Panel:
    box: tuple[int, int, int, int]
    extent: tuple[float, float, float, float]
    columns: list[tuple[int, int]]

    def boundary_pixel(self, x, y):
        """Find the panel pixel whose center is nearest the cut projection."""
        left, _, right, _ = self.box
        i = min(max(int(x), left), right - 1)
        top, bottom = self.columns[i - left]
        row = int(y)
        j = min(max(row, top), bottom - 1)
        if j == row or i + 1 == right:
            return i, j

        # The tab widens to the right, so columns to the left cannot help.
        # The next column spans y and has a center within one row of it.
        # Any farther column costs more than that in horizontal distance.
        low, high = self.columns[i + 1 - left]
        k = min(max(row, low), high - 1)
        if k != j:
            here = math.hypot(i + .5 - x, j + .5 - y)
            adjacent = math.hypot(i + 1.5 - x, k + .5 - y)
            if adjacent + _PIXEL_EPSILON < here:
                return i + 1, k
        return i, j


def _panel(points, size):
    # The four walls, eight flaps and tapered tab all have vertical sides.
    (x0, a), (x1, b), (xr, c), (xl, d) = points
    if not (0 <= x0 == xl < x1 == xr <= size[0]
            and 0 <= b <= a < d <= c <= size[1]):
        raise ValueError('invalid slotted panel bounds or winding')
    left, top, right, bottom = map(_start, (x0, b, x1, c))
    _check_size((right - left, bottom - top), MAX_SHEET_PIXELS)
    if a == b and d == c:
        columns = [(top, bottom)] * (right - left)
    else:
        columns = []
        for x in range(left, right):
            t = (x + .5 - x0) / (x1 - x0)
            low = _start(a + t * (b - a))
            high = _start(d + t * (c - d))
            # A narrow tip can miss every sample in the first few columns.
            if low < high:
                columns.append((low, high))
            else:
                left += 1
        if not columns:
            raise ValueError('increase pixels_per_m to sample the glue tab')
    return _Panel((left, top, right, bottom), (x0, b, x1, c), columns)


def _place(sheet, occupied, panel, image, degrees, side):
    left, top, right, bottom = panel.box
    size = right - left, bottom - top
    mask = None
    if any(span != (top, bottom) for span in panel.columns):
        mask = Image.new('L', size)
        for x, (low, high) in enumerate(panel.columns):
            mask.paste(255, (x, low - top, x + 1, high - top))
    # Reserve the board independently of the supplied artwork's alpha.
    occupied.paste(255, panel.box, mask)
    if image is None:
        return
    tile = image.convert('RGBA')
    if degrees:
        tile = tile.transpose(_TURNS[degrees])
    if side == 'inside':
        tile = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    # Sample in the continuous sheet rectangle, even at fractional scores.
    x0, y0, x1, y1 = panel.extent
    sx, sy = tile.width / (x1 - x0), tile.height / (y1 - y0)
    tile = tile.transform(size, Image.Transform.AFFINE,
                          (sx, 0, (left - x0) * sx, 0, sy, (top - y0) * sy),
                          resample=Image.Resampling.NEAREST)
    sheet.paste(tile, panel.box, mask)


def _cut_parts(polygons, cuts):
    """Pair each exterior cut with its owner, splitting slot floors at scores."""
    for name in sorted(polygons):
        points = polygons[name]
        for a, b in zip(points, points[1:] + points[:1]):
            for c, d in cuts:
                if (a, b) == (c, d) or (a, b) == (d, c):
                    yield name, a, b
                elif a[1] == b[1] == c[1] == d[1]:
                    # Shoulders are only part of a wall edge. A single slot
                    # floor spans two adjoining walls with different artwork.
                    lo = max(min(a[0], b[0]), min(c[0], d[0]))
                    hi = min(max(a[0], b[0]), max(c[0], d[0]))
                    if lo < hi:
                        yield name, (lo, a[1]), (hi, a[1])


def _extend(sheet, occupied, panels, edges, radius):
    """Copy from the closest cut within the Euclidean bleed band, one row at a time."""
    radius += _PIXEL_EPSILON
    pixels, inside = sheet.load(), occupied.load()
    edges = tuple(edges)
    for j in range(sheet.height):
        y = j + .5
        best = [math.inf] * sheet.width
        for name, (x0, y0), (x1, y1) in edges:
            if not min(y0, y1) - radius <= y <= max(y0, y1) + radius:
                continue
            left = max(0, math.floor(min(x0, x1) - radius))
            right = min(sheet.width, math.ceil(max(x0, x1) + radius))
            dx, dy = x1 - x0, y1 - y0
            length2 = dx * dx + dy * dy
            panel = panels[name]
            for i in range(left, right):
                if inside[i, j]:
                    continue
                # Clamp the projection to the segment to keep corners round.
                x = i + .5
                t = min(1, max(0, ((x - x0) * dx + (y - y0) * dy) / length2))
                u, v = x0 + t * dx, y0 + t * dy
                distance = math.hypot(x - u, y - v)
                # Cuts arrive in panel ID order. Keep the first within rounding error.
                if distance <= radius and distance + _PIXEL_EPSILON < best[i]:
                    best[i] = distance
                    pixels[i, j] = pixels[panel.boundary_pixel(u, v)]


def compose_artwork(spec, artwork, *, pixels_per_m, rotations=None, side='outside', bleed_m=None):
    """Return an RGBA sheet for one side of a build_fefco_0201_spec blank.

    Supply panel IDs mapped to Pillow images and optional clockwise rotations
    in degrees as read from that side. Both sheets share outside-view coordinates
    and start at (-bleed_m, -bleed_m). Unpainted panels remain transparent.
    """
    _check_side(side)
    if spec.get('preset') != 'fefco_0201' or spec.get('unit') != 'm':
        raise ValueError('expected a FEFCO 0201 spec in meters')
    scale = _number(pixels_per_m)
    bleed = _number(spec['allowances_m']['bleed_m'] if bleed_m is None else bleed_m)
    if scale <= 0 or bleed < 0:
        raise ValueError('pixels_per_m must be positive and bleed_m non-negative')
    bounds = spec['bounds_m']
    span = [(_number(bounds[key]) + 2 * bleed) * scale for key in ('width', 'height')]
    if not all(0 < value < math.inf for value in span):
        raise ValueError('sheet dimensions must be positive and finite')
    size = tuple(math.ceil(round(value, 9)) for value in span)
    _check_size(size, MAX_SHEET_PIXELS)

    rotations = {} if rotations is None else rotations
    if not isinstance(artwork, Mapping) or not isinstance(rotations, Mapping):
        raise ValueError('artwork and rotations must be keyed by panel ID')
    polygons, tree = spec['panels'], spec['panel_tree']
    if set(polygons) != set(tree):
        raise ValueError('panel tree does not match the blank')
    if set(rotations) - set(artwork):
        raise ValueError('rotation refers to a panel without artwork')
    for name, image in artwork.items():
        if name not in polygons:
            raise ValueError(f'unknown artwork panel {name!r}')
        if not isinstance(image, Image.Image):
            raise ValueError(f'{name} requires a Pillow image')
        _check_size(image.size, MAX_SOURCE_PIXELS)
        turn = rotations.get(name, 0)
        if type(turn) is not int or turn not in _TURNS:
            raise ValueError('rotations must be 0, 90, 180 or 270 degrees')

    cuts = spec['segments']['cut']
    if validate_layout(polygons, cuts, spec['segments']['crease']):
        raise ValueError('invalid panel or cut geometry')
    evaluate_panels(tree, {}, unit_scale=1)
    for name, points in polygons.items():
        if tree[name]['vertices'] != points:
            raise ValueError(f'inconsistent panel tree for {name}')

    def to_pixels(points):
        return tuple((round((x + bleed) * scale, 9), round((y + bleed) * scale, 9))
                     for x, y in points)

    outlines = {name: to_pixels(points) for name, points in polygons.items()}
    panels = {name: _panel(points, size) for name, points in outlines.items()}
    # All source, destination and intermediate image sizes are now bounded.
    sheet = Image.new('RGBA', size)
    occupied = Image.new('L', size)
    for name, panel in panels.items():
        _place(sheet, occupied, panel, artwork.get(name), rotations.get(name, 0), side)
    if bleed:
        edges = _cut_parts(outlines, [to_pixels(segment) for segment in cuts.values()])
        _extend(sheet, occupied, panels, edges, bleed * scale)
    return sheet
