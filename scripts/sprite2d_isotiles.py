#!/usr/bin/env python3
"""Build verified 16/47-tile auto-tile atlases and 2:1 isometric tile packs.

Deterministic assembly of supplied PNG artwork. It neither generates nor approves art.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zlib

from PIL import Image, ImageChops

from asset_contracts import MAX_SOURCE_BYTES, MAX_SOURCE_PIXELS
from atomic_publish import _rename_no_replace

MAX_TILE = 512
MAX_ISO_WIDTH = 1024
MAX_ISO_TILES = 64
MAX_ATLAS_PIXELS = 16_000_000
ATLAS, METADATA, TILED = 'tiles.png', 'tilepack.json', 'tiles.tsj'

# Clockwise from the top. A set bit means that neighbor has the same terrain.
# Godot spells these as TileData terrains_peering_bit names.
SIDES = {'top_side': (0, -1), 'right_side': (1, 0), 'bottom_side': (0, 1), 'left_side': (-1, 0)}
NEIGHBORS = {'top_side': (0, -1), 'top_right_corner': (1, -1), 'right_side': (1, 0),
             'bottom_right_corner': (1, 1), 'bottom_side': (0, 1), 'bottom_left_corner': (-1, 1),
             'left_side': (-1, 0), 'top_left_corner': (-1, -1)}
BITS = {16: {name: 1 << index for index, name in enumerate(SIDES)},
        47: {name: 1 << index for index, name in enumerate(NEIGHBORS)}}
CORNERS = {'top_right_corner': ('top_side', 'right_side'), 'bottom_right_corner': ('bottom_side', 'right_side'),
           'bottom_left_corner': ('bottom_side', 'left_side'), 'top_left_corner': ('top_side', 'left_side')}
# Each side with the corners at its two ends, in reading order along that side.
SIDE_ENDS = {'top_side': ('top_left_corner', 'top_right_corner'), 'right_side': ('top_right_corner', 'bottom_right_corner'),
             'bottom_side': ('bottom_left_corner', 'bottom_right_corner'), 'left_side': ('top_left_corner', 'bottom_left_corner')}
OPPOSITE = {'top_side': 'bottom_side', 'right_side': 'left_side', 'bottom_side': 'top_side', 'left_side': 'right_side'}
TEMPLATE = ('isolated', 'vertical', 'horizontal', 'cross', 'full')
SEAM_RULES = ('identical', 'interchangeable')
EDGES = ('pixel', 'antialiased')


def reduce_mask(mask):
    """Clear each corner bit of an 8-bit mask whose two sides are not both set."""
    if type(mask) is not int or not 0 <= mask < 256:
        raise ValueError('an 8-bit tile mask must be an integer from 0 to 255')
    bits = BITS[47]
    for corner, sides in CORNERS.items():
        if not all(mask & bits[side] for side in sides):
            mask &= ~bits[corner]
    return mask


def tile_masks(count):
    """Masks in atlas order: all 16 side masks, or the 47 reduced side-and-corner masks."""
    if type(count) is not int or count not in BITS:
        raise ValueError('auto-tile sets have 16 or 47 tiles')
    return tuple(range(16)) if count == 16 else tuple(sorted({reduce_mask(mask) for mask in range(256)}))


def connections(mask, count):
    return tuple(name for name, bit in BITS[count].items() if mask & bit)


def read_png(source, label='source'):
    """Read one bounded still 8-bit PNG as RGBA; return it with its byte identity."""
    path = Path(source)
    if not path.is_file():
        raise ValueError(label + ' must be an existing regular PNG file')
    with path.open('rb') as stream:
        data = stream.read(MAX_SOURCE_BYTES + 1)
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError(label + ' exceeds the 64 MiB encoded-file bound')
    # Check the header before Pillow sees the file. Byte 24 is the PNG bit depth.
    if data[:8] != b'\x89PNG\r\n\x1a\n' or data[12:16] != b'IHDR' or len(data) < 33:
        raise ValueError(label + ' is not a PNG image')
    width, height = int.from_bytes(data[16:20], 'big'), int.from_bytes(data[20:24], 'big')
    if not 0 < width * height <= MAX_SOURCE_PIXELS:
        raise ValueError(f'{label} must have between 1 and {MAX_SOURCE_PIXELS} pixels')
    if data[24] > 8:
        raise ValueError(label + ' uses 16-bit channels; convert it to 8-bit first, so that no pixel changes silently')
    # Pillow can replace the checked header with a later IHDR before the first IDAT.
    offset = 8
    while offset + 8 <= len(data):
        kind = data[offset + 4:offset + 8]
        if kind == b'IDAT':
            break
        if kind == b'IHDR' and offset != 8:
            raise ValueError(label + ' has more than one PNG header')
        offset += int.from_bytes(data[offset:offset + 4], 'big') + 12  # Length, type, payload and CRC.
    try:
        with Image.open(io.BytesIO(data), formats=['PNG']) as opened:
            if getattr(opened, 'n_frames', 1) != 1:
                raise ValueError('animated PNG is unsupported')
            image = opened.convert('RGBA')
    except (OSError, SyntaxError, ValueError, zlib.error, Image.DecompressionBombError) as exc:
        raise ValueError(f'{label} is not a readable still PNG image: {exc}') from exc
    return clear_transparent(image), {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data),
                                      'width': width, 'height': height}


def clear_transparent(image):
    """Copy as RGBA with every fully transparent pixel set to (0, 0, 0, 0)."""
    result = image.convert('RGBA')
    result.paste((0, 0, 0, 0), mask=result.getchannel('A').point(lambda alpha: 255 if alpha == 0 else 0))
    return result


def _size(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{label} must be an integer from {low} to {high}')
    return value


def _mismatch(left, right):
    """Count the RGBA pixels that differ between two equally sized strips."""
    a, b = left.tobytes(), right.tobytes()
    return 0 if a == b else sum(a[i:i + 4] != b[i:i + 4] for i in range(0, len(a), 4))


def _border(tile, side):
    width, height = tile.size
    return tile.crop({'top_side': (0, 0, width, 1), 'right_side': (width - 1, 0, width, height),
                      'bottom_side': (0, height - 1, width, height), 'left_side': (0, 0, 1, height)}[side])


def verify_seams(tiles, count, rule='identical'):
    """Compare every border that can meet another tile, and raise on any differing pixel.

    Two tiles can meet at a connected side only if they agree on the corners at both
    ends of it, so all borders with the same corners form one group.

    identical: every border in a group, on both facing sides, has the same pixels.
    interchangeable: the borders of one side have the same pixels, so every placement
    repeats the same join. facing_difference_px reports how much its two sides differ.
    """
    if rule not in SEAM_RULES:
        raise ValueError('seam rule must be one of: ' + ', '.join(SEAM_RULES))
    masks = tile_masks(count)
    if set(tiles) != set(masks):
        raise ValueError(f'a {count}-tile set needs exactly its {count} masks')
    size = tiles[0].size
    if any(tile.mode != 'RGBA' or tile.size != size for tile in tiles.values()):
        raise ValueError('every tile must be RGBA with the same dimensions')
    bits, groups = BITS[count], {}
    for mask in masks:
        for side in SIDES:
            if mask & bits[side]:
                ends = tuple(bool(mask & bits.get(corner, 0)) for corner in SIDE_ENDS[side])
                groups.setdefault((side, ends), []).append((mask, _border(tiles[mask], side)))
    compared = mismatched = facing = 0
    worst = None
    for (side, ends), borders in groups.items():
        # The bottom and right borders are measured against the top or left border they meet.
        opposite = groups[OPPOSITE[side], ends][0][1]
        reference = opposite if rule == 'identical' and side in ('bottom_side', 'right_side') else borders[0][1]
        if side in ('bottom_side', 'right_side'):
            facing += _mismatch(borders[0][1], opposite)
        for mask, border in borders:
            different = _mismatch(border, reference)
            compared += 1
            mismatched += different
            if different and (worst is None or different > worst[0]):
                worst = different, mask, side
    if mismatched:
        message = (f'tile seams do not match: border_mismatch_px={mismatched} under the {rule} rule; '
                   f'the largest is {worst[0]} px on the {worst[2]} of mask {worst[1]}')
        if rule == 'identical':
            message += '. For artwork that wraps without a repeated pixel line, use --seam-rule interchangeable.'
        raise ValueError(message)
    return {'rule': rule, 'borders_compared': compared, 'border_mismatch_px': 0, 'facing_difference_px': facing}


def compose_tiles(template, count):
    """Cut quarters from isolated, vertical, horizontal, cross and full tiles into a set.

    A 16-tile mask cannot say whether a diagonal neighbor exists. Its tiles therefore
    always use the inner corners of the cross tile, and never need the full tile.
    """
    masks, names = tile_masks(count), TEMPLATE[:4] if count == 16 else TEMPLATE
    if set(template) - set(TEMPLATE) or not set(names) <= set(template):
        raise ValueError('template needs exactly these tiles: ' + ', '.join(names))
    size = template['isolated'].size
    if any(tile.mode != 'RGBA' or tile.size != size for tile in template.values()):
        raise ValueError('every template tile must be RGBA with the same dimensions')
    (width, height), bits = size, BITS[count]
    x, y = _size(width, 2, MAX_TILE, 'tile width') // 2, _size(height, 2, MAX_TILE, 'tile height') // 2
    # Quarters from different template tiles meet at the center lines, so tiles that can
    # supply neighboring quarters must agree on the two pixel lines at each of them.
    center = {'column': ((x - 1, 0, x + 1, height), (('isolated', 'horizontal'), ('vertical', 'cross', 'full'))),
              'row': ((0, y - 1, width, y + 1), (('isolated', 'vertical'), ('horizontal', 'cross', 'full')))}
    for line, (box, families) in center.items():
        for first, *others in families:
            for other in others:
                different = _mismatch(template[first].crop(box), template[other].crop(box)) if other in names else 0
                if different:
                    raise ValueError(f'template tiles {first} and {other} differ by {different} px '
                                     f'on their center {line}, so their quarters cannot be joined')
    boxes = {'top_left_corner': (0, 0, x, y), 'top_right_corner': (x, 0, width, y),
             'bottom_left_corner': (0, y, x, height), 'bottom_right_corner': (x, y, width, height)}
    tiles = {}
    for mask in masks:
        tile = Image.new('RGBA', size)
        for corner, box in boxes.items():
            vertical, horizontal = (bool(mask & bits[side]) for side in CORNERS[corner])
            name = ('full' if mask & bits.get(corner, 0) else 'cross' if vertical and horizontal
                    else 'vertical' if vertical else 'horizontal' if horizontal else 'isolated')
            tile.paste(template[name].crop(box), box)
        tiles[mask] = tile
    return tiles


def diamond_mask(tile_width, edge='pixel'):
    """Alpha of a 2:1 diamond whose copies, spaced half a tile apart, cover the plane once.

    Pixel edges keep pixels whose center is inside. Antialiased edges use exact area
    coverage: a 2:1 edge covers 1/4 or 3/4 of each pixel it crosses, stored as 64 and 191.
    """
    _size(tile_width, 4, MAX_ISO_WIDTH, 'isometric tile width')
    if tile_width % 4:
        raise ValueError('isometric tile width must be a multiple of 4, so that half a tile is a whole pixel offset')
    if edge not in EDGES:
        raise ValueError('diamond edge must be one of: ' + ', '.join(EDGES))
    height, rows = tile_width // 2, []
    for row in range(height):
        inset = abs(2 * row + 1 - height)
        side = b'\0' * inset if edge == 'pixel' else b'\0' * (inset - 1) + b'\x40\xbf'
        rows.append(side + b'\xff' * (tile_width - 2 * len(side)) + side[::-1])
    return Image.frombytes('L', (tile_width, height), b''.join(rows))


def isometric_tile(image, tile_width, *, edge='pixel', origin=None):
    """Cut one diamond from artwork that is already drawn in 2:1 projection."""
    mask = diamond_mask(tile_width, edge)
    image = image.convert('RGBA')
    if origin is None:
        if image.size != mask.size:
            raise ValueError(f'source must be exactly {mask.width}x{mask.height}, or choose a crop origin; '
                             f'got {image.width}x{image.height}')
        origin = 0, 0
    if len(origin) != 2 or any(type(value) is not int for value in origin):
        raise ValueError('crop origin must be two integers')
    left, top = origin
    if left < 0 or top < 0 or left + mask.width > image.width or top + mask.height > image.height:
        raise ValueError('the isometric crop reaches outside its source image')
    tile = image.crop((left, top, left + mask.width, top + mask.height))
    # Transparency inside the diamond would leave a hole in every floor made from it.
    holes = ImageChops.multiply(ImageChops.invert(tile.getchannel('A')),
                                mask.point(lambda alpha: 255 if alpha else 0))
    if holes.getbbox():
        raise ValueError(f'source has {mask.width * mask.height - holes.histogram()[0]} pixels inside the diamond '
                         'that are not fully opaque')
    tile.putalpha(mask)
    return clear_transparent(tile)


def verify_diamond(tile):
    """Check that half-tile copies of this alpha add up to one full layer at every pixel."""
    alpha = tile.getchannel('A')
    shifted = ImageChops.offset(alpha, alpha.width // 2, alpha.height // 2)
    wrong = alpha.width * alpha.height - ImageChops.difference(shifted, ImageChops.invert(alpha)).histogram()[0]
    if wrong:
        raise ValueError(f'isometric alpha leaves gaps or overlaps at {wrong} pixels')
    return wrong


def _atlas(tiles, columns):
    """Encode the atlas, then return its bytes and the tiles decoded back out of them."""
    width, height = tiles[0].size
    rows = -(-len(tiles) // columns)
    if width * columns * height * rows > MAX_ATLAS_PIXELS:
        raise ValueError(f'atlas exceeds {MAX_ATLAS_PIXELS} pixels; use fewer or smaller tiles')
    sheet = Image.new('RGBA', (width * columns, height * rows))
    boxes = [(index % columns * width, index // columns * height) for index in range(len(tiles))]
    for tile, position in zip(tiles, boxes):
        sheet.paste(tile, position)
    stream = io.BytesIO()
    sheet.save(stream, 'PNG')
    with Image.open(io.BytesIO(stream.getvalue())) as opened:
        decoded = opened.convert('RGBA')
    return stream.getvalue(), [decoded.crop((x, y, x + width, y + height)) for x, y in boxes], decoded.size


def _pack(layout, tiles, columns, sources):
    """Return the parts every pack shares: atlas bytes, decoded tiles, metadata and Tiled tileset."""
    data, decoded, (width, height) = _atlas(tiles, columns)
    tile_width, tile_height = tiles[0].size
    metadata = {
        'schema_version': 1, 'kind': 'sprite2d-tile-pack', 'layout': layout,
        'image': {'path': ATLAS, 'sha256': hashlib.sha256(data).hexdigest(), 'width': width, 'height': height},
        'tile_width': tile_width, 'tile_height': tile_height, 'columns': columns, 'tile_count': len(tiles),
        'tiles': [{'index': index, 'x': index % columns * tile_width, 'y': index // columns * tile_height}
                  for index in range(len(tiles))],
        'sources': sources, 'visually_reviewed': False}
    # Tiled counts every grid cell of the image, including the unused last cell of a 47-tile atlas.
    tiled = {'type': 'tileset', 'version': '1.10', 'name': layout, 'image': ATLAS, 'imagewidth': width,
             'imageheight': height, 'tilewidth': tile_width, 'tileheight': tile_height, 'margin': 0, 'spacing': 0,
             'columns': columns, 'tilecount': columns * (height // tile_height)}
    return data, decoded, metadata, tiled


def build_autotiles(tiles, count, *, rule='identical', sources=()):
    """Assemble a complete mask-to-image mapping and return the files of its pack."""
    masks = tile_masks(count)
    if set(tiles) != set(masks):
        raise ValueError(f'a {count}-tile set needs exactly its {count} masks')
    for mask, tile in tiles.items():
        _size(tile.width, 2, MAX_TILE, 'tile width')
        _size(tile.height, 2, MAX_TILE, 'tile height')
        if tile.size != tiles[0].size:
            raise ValueError(f'tile for mask {mask} is {tile.width}x{tile.height}, not {tiles[0].width}x{tiles[0].height}')
        if not tile.convert('RGBA').getchannel('A').getbbox():
            raise ValueError(f'tile for mask {mask} is fully transparent')
    data, decoded, metadata, tiled = _pack(f'autotile-{count}', [clear_transparent(tiles[mask]) for mask in masks],
                                           4 if count == 16 else 8, list(sources))
    metadata['seams'] = verify_seams(dict(zip(masks, decoded)), count, rule)
    metadata['bit_values'] = BITS[count]
    # Index this with the mask built from a cell's neighbors; no reduction is needed first.
    metadata['mask_to_index'] = [masks.index(mask if count == 16 else reduce_mask(mask))
                                 for mask in range(16 if count == 16 else 256)]
    for entry, mask in zip(metadata['tiles'], masks):
        entry['mask'] = mask
        entry['godot_peering_bits'] = list(connections(mask, count))
    metadata['godot'] = {'tile_shape': 'TILE_SHAPE_SQUARE',
                         'terrain_mode': 'TERRAIN_MODE_MATCH_SIDES' if count == 16
                         else 'TERRAIN_MODE_MATCH_CORNERS_AND_SIDES'}
    # A Tiled wangid runs clockwise from the top like NEIGHBORS; 0 leaves that side or corner unset.
    tiled['wangsets'] = [{'name': 'terrain', 'type': 'edge' if count == 16 else 'mixed', 'tile': -1,
                          'colors': [{'name': 'terrain', 'color': '#4caf50', 'tile': masks.index(max(masks)), 'probability': 1}],
                          'wangtiles': [{'tileid': index, 'wangid': [int(name in connections(mask, count)) for name in NEIGHBORS]}
                                        for index, mask in enumerate(masks) if mask]}]
    return _files(data, metadata, tiled)


def build_isometric(images, tile_width, *, edge='pixel', origin=None, sources=()):
    """Mask 1 to 64 images to one diamond size and return the files of their pack."""
    tiles = []
    # An iterator keeps only one full source in memory, because each is cropped as it arrives.
    for index, image in enumerate(images):
        if index == MAX_ISO_TILES:
            raise ValueError(f'an isometric pack holds at most {MAX_ISO_TILES} tiles')
        try:
            tiles.append(isometric_tile(image, tile_width, edge=edge, origin=origin))
        except ValueError as exc:
            raise ValueError(f'isometric source {index}: {exc}') from exc
    if not tiles:
        raise ValueError('an isometric pack needs at least one tile')
    data, decoded, metadata, tiled = _pack('isometric', tiles, min(len(tiles), 8), list(sources))
    metadata['diamond'] = {'edge': edge, 'coverage_error_px': sum(verify_diamond(tile) for tile in decoded),
                           'step': [tile_width // 2, tile_width // 4]}
    metadata['godot'] = {'tile_shape': 'TILE_SHAPE_ISOMETRIC', 'tile_layout': 'TILE_LAYOUT_DIAMOND_DOWN'}
    tiled['grid'] = {'orientation': 'isometric', 'width': tile_width, 'height': tile_width // 2}
    return _files(data, metadata, tiled)


def _files(data, metadata, tiled):
    encode = lambda value: (json.dumps(value, indent=2) + '\n').encode('utf-8')
    return {ATLAS: data, METADATA: encode(metadata), TILED: encode(tiled)}


def read_template(source, count, tile_width, tile_height):
    """Split a horizontal template strip in TEMPLATE order."""
    names = TEMPLATE[:4] if count == 16 else TEMPLATE
    _size(tile_width, 2, MAX_TILE, 'tile width')
    _size(tile_height, 2, MAX_TILE, 'tile height')
    strip, record = read_png(source, 'template')
    if strip.height != tile_height or strip.width not in {tile_width * len(names), tile_width * len(TEMPLATE)}:
        raise ValueError(f'template must be a {tile_width * len(names)}x{tile_height} strip of ' + ', '.join(names)
                         + f'; got {strip.width}x{strip.height}')
    return {name: strip.crop((index * tile_width, 0, (index + 1) * tile_width, tile_height))
            for index, name in enumerate(names)}, record


def read_tiles(directory, count):
    """Read a directory that holds exactly one MASK.png for every mask of the set."""
    root, expected = Path(directory), {f'{mask}.png': mask for mask in tile_masks(count)}
    if not root.is_dir():
        raise ValueError('tiles must be an existing directory')
    found = {path.name for path in root.iterdir() if path.suffix.lower() == '.png'}
    if found != set(expected):
        missing, extra = sorted(set(expected) - found), sorted(found - set(expected))
        raise ValueError(f'tiles directory needs one PNG per mask; {len(missing)} missing {missing[:5]}, '
                         f'{len(extra)} unexpected {extra[:5]}')
    tiles, records = {}, []
    for name, mask in expected.items():
        tiles[mask], record = read_png(root / name, name)
        if max(tiles[mask].size) > MAX_TILE:
            raise ValueError(f'{name} exceeds the {MAX_TILE}-pixel tile bound')
        records.append({'mask': mask, **record})
    return tiles, records


def publish(files, destination):
    """Write a complete pack to a new directory, or nothing."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError('output directory must not exist')
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.tilepack-', dir=destination.parent))
    try:
        for name, data in files.items():
            (stage / name).write_bytes(data)
        _rename_no_replace(stage, destination)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return json.loads(files[METADATA])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    auto = commands.add_parser('autotile', help='Build a 16- or 47-tile set from a template strip or finished tiles.')
    auto.add_argument('--set', type=int, choices=tuple(BITS), required=True, dest='count')
    source = auto.add_mutually_exclusive_group(required=True)
    source.add_argument('--template', help='Horizontal PNG strip: ' + ', '.join(TEMPLATE) + ' (a 16-tile set can omit full).')
    source.add_argument('--tiles', help='Directory with one MASK.png per tile.')
    auto.add_argument('--tile-width', type=int, help='Required with --template.')
    auto.add_argument('--tile-height', type=int, help='Required with --template.')
    auto.add_argument('--seam-rule', choices=SEAM_RULES, default='identical',
                      help='By default, identical requires equal facing borders. '
                           'interchangeable allows wrapping without a repeated pixel line.')
    iso = commands.add_parser('isometric', help='Mask 2:1 artwork to diamond tiles.')
    iso.add_argument('--source', action='append', required=True, help='PNG source; repeat for more tiles.')
    iso.add_argument('--tile-width', type=int, required=True, help='Twice the tile height, and a multiple of 4.')
    iso.add_argument('--edge', choices=EDGES, default='pixel')
    iso.add_argument('--origin', type=int, nargs=2, metavar=('X', 'Y'), help='Crop origin in every larger source.')
    for command in (auto, iso):
        command.add_argument('--output', required=True, help='New directory for the pack.')
    args = parser.parse_args(argv)
    try:
        if args.command == 'isometric':
            records = []

            def images():
                for index, path in enumerate(args.source):
                    image, record = read_png(path, f'isometric source {index}')
                    records.append(record)
                    yield image
            files = build_isometric(images(), args.tile_width, edge=args.edge, origin=args.origin, sources=records)
        else:
            if (args.template is None) == (args.tile_width is not None or args.tile_height is not None):
                raise ValueError('give --tile-width and --tile-height with --template, and neither with --tiles')
            if args.template is None:
                tiles, records = read_tiles(args.tiles, args.count)
            else:
                template, record = read_template(args.template, args.count, args.tile_width, args.tile_height)
                tiles, records = compose_tiles(template, args.count), [record]
            files = build_autotiles(tiles, args.count, rule=args.seam_rule, sources=records)
        print(json.dumps({'ok': True, 'files': sorted(files), 'pack': publish(files, args.output)}, indent=2))
        return 0
    except (ValueError, OSError) as exc:
        print(json.dumps({'ok': False, 'command': args.command, 'error': str(exc)}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
