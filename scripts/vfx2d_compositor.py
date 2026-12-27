#!/usr/bin/env python3
"""Add a ground shadow, a rim light and a glow to a transparent RGBA drawing.

The rim light and the glow are screened on, so they only brighten and never clip a
color. The rim light leaves the outline alone; the glow and the shadow may reach past it.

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

try:
    from PIL import Image, ImageChops, ImageDraw, ImageFilter
    from asset_contracts import MAX_SOURCE_BYTES, MAX_SOURCE_PIXELS, PILLOW_VERSION
except ImportError:             # reported as this tool's own error, see _need_pillow
    Image = None

SHADOWS = 'ellipse', 'projected'
MIN_REACH, MAX_REACH = .5, 64.  # pixels: rim thickness and glow radius
MAX_BLUR = 64.
MIN_FLATNESS = .05
MAX_LEAN = 4.
MAX_GLOW = 4.
MAX_PADDING = 1024
ALPHA_THRESHOLD = 16            # fainter rows do not count as the feet
_MAX_WORK = 4_000_000           # pixels in one intermediate layer


def _need_pillow():
    if Image is None:
        raise ValueError('Pillow 10.1 or newer is required; install requirements-test.txt')


def _number(value, low, high, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f'{label} must be a number from {low:g} to {high:g}')
    return float(value)


def _color(value, label):
    if not isinstance(value, str) or not re.fullmatch('#[0-9a-fA-F]{6}', value):
        raise ValueError(f'{label} must be a #rrggbb color')
    return tuple(bytes.fromhex(value[1:]))


def _work(box):
    """Round a box outward and refuse one that is too large to compute."""
    box = tuple(math.floor(side) for side in box[:2]) + tuple(math.ceil(side) for side in box[2:])
    if (box[2] - box[0]) * (box[3] - box[1]) > _MAX_WORK:
        raise ValueError(f'an effect would cover more than {_MAX_WORK} pixels; use smaller settings or a smaller drawing')
    return box


def _grow(box, margin):
    return box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin


def _scaled(band, share):
    return band.point([round(value * share) for value in range(256)])


def _tint(band, color):
    """The color times the band, as three bands."""
    return [_scaled(band, channel / 255) for channel in color]


def _baseline(alpha):
    """The lower edge of the lowest row that is more than a faint trace."""
    box = alpha.point([0] * ALPHA_THRESHOLD + [255] * (256 - ALPHA_THRESHOLD)).getbbox()
    return box and box[3]


def _spread(alpha):
    """Mean X of the drawing's mass and half the width of the ellipse that is spread as widely."""
    data, width = alpha.tobytes(), alpha.width
    columns = [sum(data[x::width]) for x in range(width)]
    mass = sum(columns)
    middle = math.fsum((x + .5) * weight for x, weight in enumerate(columns)) / mass
    # Each pixel is itself one wide, which adds 1/12. The deviation of an ellipse is half its half-width.
    return middle, 2 * math.sqrt(math.fsum((x + .5 - middle) ** 2 * weight for x, weight in enumerate(columns)) / mass + 1 / 12)


def _project_shadow(alpha, box, caster_box, *, ground, flatness, lean):
    """Project the caster into the shadow box and average the subpixel samples."""
    left, top, right, bottom = caster_box
    width, height = box[2] - box[0], box[3] - box[1]
    slope = 1 / flatness
    # Keep adjacent samples within one source pixel along both axes.
    detail = max(4, math.ceil(abs(slope) * max(1, abs(lean))))
    crop_bottom = math.ceil(bottom)
    caster = alpha.crop((left - 2, top - 2, right + 2, crop_bottom + 1))
    # Interpolate to clear on the lower edge, even when there is more drawing below the ground.
    caster.paste(0, (0, caster.height - 1, caster.width, caster.height))
    if bottom < crop_bottom:
        last_row = 0, caster.height - 2, caster.width, caster.height - 1
        caster.paste(_scaled(caster.crop(last_row), bottom % 1), last_row)

    # Tile the supersampled image so large shadows keep their sampling rate within the work limit.
    tile_width = min(width, _MAX_WORK // detail)
    tile_height = _MAX_WORK // (tile_width * detail)
    cover = Image.new('L', (width, height))
    for y in range(0, height, tile_height):
        # Undo the flattening and lean at this tile's top edge.
        source_height = (ground - (box[1] + y)) * slope
        source_x = box[0] - lean * source_height - (left - 2)
        source_y = ground - source_height - (top - 2)
        rows = min(tile_height, height - y) * detail
        for x in range(0, width, tile_width):
            size = min(tile_width, width - x), rows
            tile = caster.transform(size, Image.Transform.AFFINE,
                                    (1, lean * slope / detail, source_x + x, 0, slope / detail, source_y),
                                    Image.Resampling.BILINEAR).reduce((1, detail))
            cover.paste(tile, (x, y))
    return cover


def drop_shadow(image, kind='ellipse', *, color='#000000', opacity=.35, blur_px=3., flatness=.25, lean=None, ground_y=None):
    """Return (shadow layer, its left top corner, settings); the layer belongs under the image.

    'ellipse' is a contact shadow centered on the ground under the drawing, flatness
    times as high as wide. 'projected' lays the silhouette on the ground: a point h
    pixels above the ground falls lean * h to the right and flatness * h up the picture,
    or down toward the viewer if flatness is negative.
    """
    if kind not in SHADOWS:
        raise ValueError('the shadow is one of: ' + ', '.join(SHADOWS))
    projected = kind == 'projected'
    fill = _color(color, 'shadow color')
    opacity = _number(opacity, 0, 1, 'shadow opacity')
    blur = _number(blur_px, 0, MAX_BLUR, 'shadow blur')
    flatness = _number(flatness, -1 if projected else MIN_FLATNESS, 1, 'shadow flatness')
    if abs(flatness) < MIN_FLATNESS:
        raise ValueError(f'shadow flatness must be at least {MIN_FLATNESS} away from 0')
    if lean is not None and not projected:
        raise ValueError('only a projected shadow has a lean')
    lean = _number(.5 if lean is None else lean, -MAX_LEAN, MAX_LEAN, 'shadow lean') if projected else None
    alpha = image.getchannel('A')
    ground = _baseline(alpha)
    if ground is None:
        raise ValueError(f'nothing casts a shadow: no pixel reaches alpha {ALPHA_THRESHOLD}')
    if ground_y is not None:
        ground = _number(ground_y, 0, image.height + MAX_PADDING, 'shadow ground')
    margin = math.ceil(3 * blur) + 4        # further than the blur reaches
    if projected:
        left, top, right, bottom = alpha.getbbox()
        bottom = min(bottom, ground)
        if bottom <= top:
            raise ValueError('nothing casts a shadow: the whole drawing is below the ground')
        heights = ground - top, ground - bottom
        ys = [ground - flatness * height for height in heights]
        shifts = [lean * height for height in heights]
        box = _work(_grow((left + min(shifts), min(ys), right + max(shifts), max(ys)), margin))
        cover = _project_shadow(alpha, box, (left, top, right, bottom), ground=ground, flatness=flatness, lean=lean)
    else:
        middle, half = _spread(alpha)
        high = max(.5, half * flatness)     # at least one pixel in all
        outline = middle - half, ground - high, middle + half, ground + high
        box = _work(_grow(outline, margin))
        width, height = box[2] - box[0], box[3] - box[1]
        detail = 4 if width * height <= _MAX_WORK // 4 else 2
        cover = Image.new('L', (width * detail, height * detail))
        ImageDraw.Draw(cover).ellipse([round((value - box[i % 2]) * detail) - (i > 1) for i, value in enumerate(outline)],
                                      fill=255)
        cover = cover.reduce(detail)
    cover = cover.filter(ImageFilter.GaussianBlur(blur))
    layer = Image.new('RGBA', cover.size, fill)
    layer.putalpha(_scaled(cover, opacity))
    return layer, box[:2], {'kind': kind, 'color': color.lower(), 'opacity': opacity, 'blur_px': blur, 'flatness': flatness,
                            'lean': lean, 'ground_y': float(ground)}


def _ray_cells(step, thickness):
    """Yield (distance, x, y) for every cell crossed by a ray from a pixel center within thickness."""
    dx, dy = step
    x = y = 0
    while True:
        # At a corner both coordinates change together. Cells touched only
        # at that point do not interrupt the ray.
        tx = (abs(x) + .5) / abs(dx) if dx else math.inf
        ty = (abs(y) + .5) / abs(dy) if dy else math.inf
        distance = min(tx, ty)
        if distance > thickness and not math.isclose(distance, thickness, rel_tol=1e-13):
            return
        # Allow for roundoff when converting the azimuth to a direction.
        corner = math.isclose(tx, ty, rel_tol=1e-13)
        if tx < ty or corner:
            x += 1 if dx > 0 else -1
        if ty < tx or corner:
            y += 1 if dy > 0 else -1
        yield distance, x, y


def _pixel_facing(alpha, step, thickness):
    """Visit every cell crossed by a ray from each pixel center, nearest first."""
    remaining = alpha
    lit = Image.new('L', alpha.size)
    for _, x, y in _ray_cells(step, thickness):
        ahead = alpha.crop((x, y, alpha.width + x, alpha.height + y))
        behind = alpha.crop((-x, -y, alpha.width - x, alpha.height - y))
        # Exclude back exits first so simultaneous exits stay dark.
        remaining = ImageChops.darker(remaining, behind)
        lit = ImageChops.lighter(lit, ImageChops.subtract(remaining, ahead))
        remaining = ImageChops.darker(remaining, ahead)
    return lit


def _facing(alpha, azimuth, thickness):
    """How much of each pixel, 0 to its alpha, lies within thickness of an edge that faces the light.

    From every pixel, walk toward the light and away from it at once. The pixel is lit
    if the drawing ends on the light's side first.
    """
    angle = math.radians(azimuth)
    direction = math.cos(angle), -math.sin(angle)
    if not any(alpha.histogram()[1:255]):
        return _pixel_facing(alpha, direction, thickness)
    step = round(direction[0], 12), round(direction[1], 12)
    width, height = alpha.size
    solid = alpha.point([0] + [255] * 255)
    # A grazing back-edge fringe has higher alpha on a side neighbor in the light's quadrant.
    forward_sides = []
    if step[0]:
        sx = 1 if step[0] > 0 else -1
        forward_sides.append(alpha.crop((sx, 0, width + sx, height)))
    if step[1]:
        sy = 1 if step[1] > 0 else -1
        forward_sides.append(alpha.crop((0, sy, width, height + sy)))
    inward = forward_sides[0] if len(forward_sides) == 1 else ImageChops.lighter(*forward_sides)
    direct = ImageChops.subtract(inward, alpha).point([255] + [0] * 255)
    cells = list(_ray_cells(direction, thickness))
    cell_index = 0
    away = away_bilinear = alpha
    lit = Image.new('L', alpha.size)
    for index in range(1, math.ceil(thickness) + 1):
        far = min(index, thickness)
        pending = None
        while cell_index < len(cells) and (cells[cell_index][0] <= far
                                           or math.isclose(cells[cell_index][0], far, rel_tol=1e-13)):
            distance, x, y = cells[cell_index]
            cell_index += 1
            ahead_cell = solid.crop((x, y, width + x, height + y))
            behind_cell = solid.crop((-x, -y, width - x, height - y))
            # Exclude clear back exits first so simultaneous exits stay dark.
            away = ImageChops.darker(away, behind_cell)
            add = ImageChops.subtract(away, ahead_cell)
            weight = min(1., thickness - distance + .5)
            if weight < 1.:
                add = _scaled(add, weight)
            pending = add if pending is None else ImageChops.lighter(pending, add)
        ahead, behind = (alpha.transform(alpha.size, Image.Transform.AFFINE,
                                         (1, 0, way * far * step[0], 0, 1, way * far * step[1]),
                                         Image.Resampling.BILINEAR) for way in (1, -1))
        away = ImageChops.darker(away, behind)
        away_bilinear = ImageChops.darker(away_bilinear, behind)
        lit = ImageChops.lighter(lit, ImageChops.subtract(away, ahead))
        if pending is not None:
            # On grazing fringes, keep a clear-cell hit only when bilinear sampling also drops.
            dropped = ImageChops.subtract(away_bilinear, ahead).point([0] + [255] * 255)
            lit = ImageChops.lighter(lit, ImageChops.darker(pending, ImageChops.lighter(direct, dropped)))
    return lit


def rim_light(image, azimuth_deg=45., *, thickness_px=3., color='#ffffff', strength=.8):
    """Return (image, settings) with the edges that face the light brightened; alpha never changes.

    azimuth_deg is where the light stands in the picture: 0 is right, 90 is above, 180 is left.
    """
    azimuth = _number(azimuth_deg, -360, 360, 'rim azimuth')
    thickness = _number(thickness_px, MIN_REACH, MAX_REACH, 'rim thickness')
    fill = _color(color, 'rim color')
    strength = _number(strength, 0, 1, 'rim strength')
    alpha = image.getchannel('A')
    box = alpha.getbbox()
    if box is None:
        raise ValueError('nothing to light: the drawing is empty')
    box = _work(_grow(box, math.ceil(thickness) + 2))
    inside = alpha.crop(box)
    lit = _facing(inside, azimuth, thickness)
    # Turning premultiplied into plain color divides by alpha: here, the lit part of each pixel.
    share = Image.merge('RGBa', (lit, lit, lit, inside)).convert('RGBA').getchannel(0)
    rgb = image.crop(box).convert('RGB')
    result = image.copy()
    piece = ImageChops.screen(rgb, Image.merge('RGB', _tint(_scaled(share, strength), fill)))
    piece.putalpha(inside)
    result.paste(piece, box[:2])
    return result, {'azimuth_deg': azimuth, 'thickness_px': thickness, 'color': color.lower(), 'strength': strength,
                    'lit_px': round(sum(share.tobytes()) / 255, 3)}


def cel_glow(image, mask, *, radius_px=6., color=None, strength=1.):
    """Return (light layer, its left top corner, settings) for the parts of the image that mask marks.

    mask is an image of the same size; brighter and more opaque means more light. The
    light has the color of the drawing under the mask, or color. The layer is
    premultiplied and belongs on top of the image, screened.
    """
    radius = _number(radius_px, MIN_REACH, MAX_REACH, 'glow radius')
    fill = None if color is None else _color(color, 'glow color')
    strength = _number(strength, 0, MAX_GLOW, 'glow strength')
    if mask.size != image.size:
        raise ValueError('the glow mask must have the same size as the drawing')
    mask = mask.convert('RGBA')
    source = ImageChops.multiply(ImageChops.multiply(mask.convert('L'), mask.getchannel('A')), image.getchannel('A'))
    box = source.getbbox()
    if box is None:
        raise ValueError('the glow mask marks no visible part of the drawing')
    box = _work(_grow(box, math.ceil(3 * radius) + 4))      # further than the blur reaches
    source = source.crop(box)
    if fill:
        bands = _tint(source, fill)
    else:
        bands = [ImageChops.multiply(band, source) for band in image.crop(box).convert('RGB').split()]
    if strength <= 1:
        # Repeated screening leaves saturated channels at 255 even for tiny strengths.
        curve = [round(value * strength) for value in range(256)]
    else:
        # A strength of 2 screens the light on twice, and so on, which never clips.
        curve = [round(255 * (1 - (1 - value / 255) ** strength)) for value in range(256)]
    bands = [band.filter(ImageFilter.GaussianBlur(radius)).point(curve) for band in bands]
    # Light hides nothing, so it is no more opaque than it is bright.
    layer = Image.merge('RGBa', (*bands, ImageChops.lighter(ImageChops.lighter(*bands[:2]), bands[2])))
    return layer, box[:2], {'radius_px': radius, 'color': color and color.lower(), 'strength': strength}


def composite(image, *, shadow=None, rim=None, glow=None, padding=0):
    """Return (RGBA image, summary) with each pass that is given.

    shadow, rim and glow hold the arguments of drop_shadow, rim_light and cel_glow as a
    dict. padding adds clear pixels on every side of the canvas.
    """
    _need_pillow()
    if type(padding) is not int or not 0 <= padding <= MAX_PADDING:
        raise ValueError(f'padding must be an integer from 0 to {MAX_PADDING}')
    if shadow is None and rim is None and glow is None:
        raise ValueError('nothing to do: ask for a shadow, a rim light or a glow')
    size = image.width + 2 * padding, image.height + 2 * padding
    if size[0] * size[1] > MAX_SOURCE_PIXELS:
        raise ValueError(f'canvas exceeds {MAX_SOURCE_PIXELS} pixels')
    image = image.convert('RGBA')
    result, notes = image, []
    summary = {'shadow': None, 'rim': None, 'glow': None}
    under = over = None
    if shadow is not None:
        *under, summary['shadow'] = drop_shadow(image, **shadow)
    if rim is not None:
        result, summary['rim'] = rim_light(image, **rim)
        if not summary['rim']['lit_px']:
            notes.append('the rim light found no edge to light. Light across a one-pixel line gives no rim. '
                         'Light along its length can brighten the facing end.')
    if glow is not None:
        *over, summary['glow'] = cel_glow(image, **glow)
        if not over[0].getbbox():
            notes.append('the glow gives no light: the drawing is black under the mask, or the settings are too weak')
    reach = 0
    for layer, (left, top) in filter(None, (under, over)):
        seen = layer.getchannel(3).getbbox()
        if seen:
            reach = max(reach, -left - seen[0], -top - seen[1], left + seen[2] - image.width, top + seen[3] - image.height)
    if reach > padding:
        raise ValueError(f'an effect would be cut off at the edge of the canvas; it needs a padding of {reach}')

    def place(layer, left=0, top=0):
        left, top = -left - padding, -top - padding
        return layer.crop((left, top, left + size[0], top + size[1]))
    result = place(result)
    if under:
        result = Image.alpha_composite(place(under[0], *under[1]), result)
    if over:
        light = place(over[0], *over[1])
        # Screening premultiplied colors and alpha alike keeps every color within its alpha.
        lit = ImageChops.screen(result.convert('RGBa'), light).convert('RGBA')
        result = Image.composite(lit, result, light.getchannel(3).point([0] + [255] * 255))
    visible = result.getchannel('A').point([0] + [255] * 255)
    return Image.composite(result, Image.new('RGBA', size), visible), {**summary, 'padding': padding, 'warnings': notes}


def _load(path, label):
    """Read one PNG or WebP drawing; label, not the path, names it in errors."""
    path = Path(path)
    if not path.is_file():      # a pipe or device has no size to check
        raise ValueError(f'the {label} is not a regular file')
    with path.open('rb') as stream:
        data = stream.read(MAX_SOURCE_BYTES + 1)
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError(f'the {label} exceeds {MAX_SOURCE_BYTES} bytes')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')     # the limits below are lower than those Pillow warns about
            with Image.open(io.BytesIO(data), formats=('PNG', 'WEBP')) as opened:
                size, mode, frames = opened.size, opened.mode, getattr(opened, 'n_frames', 1)
                image = None
                if frames == 1 and size[0] * size[1] <= MAX_SOURCE_PIXELS and not mode.startswith('I'):
                    image = opened.convert('RGBA')
    # Pillow can also raise IndexError, TypeError or struct.error on damaged chunks after the pixels.
    except (ValueError, OSError, SyntaxError, EOFError, Image.DecompressionBombError, IndexError, TypeError, struct.error):
        raise ValueError(f'the {label} is not a readable PNG or WebP drawing') from None
    if frames != 1:
        raise ValueError(f'the {label} is animated; save a single frame')
    if size[0] * size[1] > MAX_SOURCE_PIXELS:
        raise ValueError(f'the {label} exceeds {MAX_SOURCE_PIXELS} pixels')
    if image is None:
        raise ValueError(f'the {label} is 16-bit grayscale; save it with 8 bits per channel')
    return image, hashlib.sha256(data).hexdigest()


def write_composite(source, destination, *, glow_mask=None, glow=None, **options):
    """Write composite.png and composite.json into a new folder, or nothing, and return the record."""
    from atomic_publish import _rename_no_replace
    _need_pillow()
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError('the output already exists; choose a new folder')
    image, source_hash = _load(source, 'drawing')
    mask_hash = None
    if glow_mask is not None:
        mask, mask_hash = _load(glow_mask, 'glow mask')
        glow = {**(glow or {}), 'mask': mask}
    result, summary = composite(image, glow=glow, **options)
    encoded = io.BytesIO()
    result.save(encoded, format='PNG')
    record = {'schema_version': 1, 'kind': 'vfx2d-composite', 'source_sha256': source_hash, 'glow_mask_sha256': mask_hash,
              **summary, 'pillow': PILLOW_VERSION,
              'image': {'path': 'composite.png', 'size': list(result.size),
                        'sha256': hashlib.sha256(encoded.getvalue()).hexdigest(),
                        'pixels_sha256': hashlib.sha256(result.tobytes()).hexdigest()}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    holder = Path(tempfile.mkdtemp(prefix='.vfx2d-', dir=destination.parent))
    try:
        stage = holder / 'payload'
        stage.mkdir()
        (stage / 'composite.png').write_bytes(encoded.getvalue())
        (stage / 'composite.json').write_bytes((json.dumps(record, indent=2) + '\n').encode('utf-8'))
        _rename_no_replace(stage, destination)
    finally:
        shutil.rmtree(holder, ignore_errors=True)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description='Add a ground shadow, a rim light and a glow to a transparent drawing.')
    parser.add_argument('--input', required=True, help='transparent PNG or WebP drawing; it is never changed')
    parser.add_argument('--output', required=True, help='new folder for composite.png and composite.json')
    parser.add_argument('--padding', type=int, default=0, metavar='N', help='clear pixels to add on every side (default: 0)')
    passes = {}

    def add(name, option, argument, **settings):
        """Add an option of one pass; the first one switches the pass on."""
        passes.setdefault(name, []).append((option, argument))
        group.add_argument('--' + option, dest=option, default=None, **settings)
    group = parser.add_argument_group('ground shadow')
    add('shadow', 'shadow', 'kind', choices=SHADOWS, help='a soft contact ellipse, or the silhouette laid on the ground')
    add('shadow', 'shadow-color', 'color', metavar='COLOR', help='#rrggbb (default: #000000)')
    add('shadow', 'shadow-opacity', 'opacity', type=float, metavar='SHARE', help='0 to 1 (default: 0.35)')
    add('shadow', 'shadow-blur', 'blur_px', type=float, metavar='PX', help='softness, 0 to 64 (default: 3)')
    add('shadow', 'shadow-flatness', 'flatness', type=float, metavar='F',
        help='height as a share of the width or of the silhouette, 0.05 to 1; negative falls toward the viewer (default: 0.25)')
    add('shadow', 'shadow-lean', 'lean', type=float, metavar='F',
        help='projected only: pixels to the right per pixel of height, -4 to 4 (default: 0.5)')
    add('shadow', 'shadow-ground', 'ground_y', type=float, metavar='Y', help='height of the ground (default: the lowest row)')
    group = parser.add_argument_group('rim light')
    add('rim', 'rim-azimuth', 'azimuth_deg', type=float, metavar='DEG', help='where the light stands: 0 right, 90 above, 180 left')
    add('rim', 'rim-thickness', 'thickness_px', type=float, metavar='PX', help='0.5 to 64 (default: 3)')
    add('rim', 'rim-color', 'color', metavar='COLOR', help='#rrggbb (default: #ffffff)')
    add('rim', 'rim-strength', 'strength', type=float, metavar='SHARE', help='0 to 1 (default: 0.8)')
    group = parser.add_argument_group('glow')
    add('glow', 'glow-mask', 'mask', metavar='FILE', help='image of the same size, bright where the drawing glows')
    add('glow', 'glow-radius', 'radius_px', type=float, metavar='PX', help='0.5 to 64 (default: 6)')
    add('glow', 'glow-color', 'color', metavar='COLOR', help='#rrggbb (default: the colors of the drawing)')
    add('glow', 'glow-strength', 'strength', type=float, metavar='F', help='0 to 4 (default: 1)')
    args = vars(parser.parse_args(argv))
    chosen = {}
    for name, options in passes.items():
        given = {argument: args[option] for option, argument in options if args[option] is not None}
        switch, argument = options[0]
        if given and argument not in given:
            parser.error(f'the other {name} options need --{switch}')
        if given:
            chosen[name] = given
    if not chosen:
        parser.error('ask for at least one of ' + ', '.join('--' + options[0][0] for options in passes.values()))
    if 'glow' in chosen:
        chosen['glow_mask'] = chosen['glow'].pop('mask')
    try:
        record = write_composite(args['input'], args['output'], padding=args['padding'], **chosen)
    except OSError as exc:      # its full text would repeat a local path
        print(json.dumps({'ok': False, 'error': f'could not read the input or write the output: {exc.strerror or "I/O error"}'}),
              file=sys.stderr)
        return 1
    except ValueError as exc:
        print(json.dumps({'ok': False, 'error': str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({'ok': True, **record}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
