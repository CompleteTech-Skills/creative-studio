"""Bounded integer planning and RGBA reconstruction for Render3D PNG tiles.

Pixel rectangles use top-left-origin, half-open integer coordinates. Crop
borders use Blender's normalized, bottom-left-origin convention.
"""
from __future__ import annotations

import math
from array import array
from pathlib import Path


MAX_PIXELS = 16_000_000
MAX_TILES = 4096
MAX_WORKING_BYTES = 768 * 1024**2


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer at least {minimum}')
    return value


def plan_tiles(width, height, *, columns, rows, overlap_px=0):
    """Return row-major tile specs with exact cores and clipped overlap bounds."""
    width = _integer(width, 'width', 1)
    height = _integer(height, 'height', 1)
    columns = _integer(columns, 'columns', 1)
    rows = _integer(rows, 'rows', 1)
    overlap_px = _integer(overlap_px, 'overlap_px')
    if width * height > MAX_PIXELS or columns * rows > MAX_TILES:
        raise ValueError('image or tile count exceeds the planning budget')
    if columns > width or rows > height:
        raise ValueError('every tile core must contain at least one pixel')
    if width * height * 50 > MAX_WORKING_BYTES:
        raise ValueError('image exceeds the reconstruction memory budget')

    result = []
    for row in range(rows):
        y_base, y_extra = divmod(height, rows)
        y0 = row * y_base + min(row, y_extra)
        y1 = y0 + y_base + (row < y_extra)
        for column in range(columns):
            x_base, x_extra = divmod(width, columns)
            x0 = column * x_base + min(column, x_extra)
            x1 = x0 + x_base + (column < x_extra)
            bx0, by0 = max(0, x0 - overlap_px), max(0, y0 - overlap_px)
            bx1, by1 = min(width, x1 + overlap_px), min(height, y1 + overlap_px)
            result.append({
                'tile_id': f'r{row:04d}c{column:04d}',
                'core': (x0, y0, x1, y1),
                'bounds': (bx0, by0, bx1, by1),
                'crop': (bx0 / width, bx1 / width,
                         1.0 - by1 / height, 1.0 - by0 / height),
            })
    return result


def _checked_plan(width, height, plan):
    if not isinstance(plan, (list, tuple)) or not plan or len(plan) > MAX_TILES:
        raise ValueError('tile plan is empty or exceeds the tile budget')
    ids = set()
    cores = []
    for spec in plan:
        if not isinstance(spec, dict) or set(spec) != {'tile_id', 'core', 'bounds', 'crop'}:
            raise ValueError('malformed tile specification')
        tid = spec['tile_id']
        if not isinstance(tid, str) or not tid or tid in ids:
            raise ValueError('tile identifiers must be unique strings')
        ids.add(tid)
        core, bounds = spec['core'], spec['bounds']
        if (not isinstance(core, tuple) or len(core) != 4 or
                not isinstance(bounds, tuple) or len(bounds) != 4):
            raise ValueError('malformed tile rectangles')
        x0, y0, x1, y1 = core
        bx0, by0, bx1, by1 = bounds
        vals = (x0, y0, x1, y1, bx0, by0, bx1, by1)
        if any(isinstance(v, bool) or not isinstance(v, int) for v in vals):
            raise ValueError('tile rectangles must use integer coordinates')
        if not (0 <= bx0 <= x0 < x1 <= bx1 <= width and
                0 <= by0 <= y0 < y1 <= by1 <= height):
            raise ValueError('tile rectangle lies outside the image')
        expected = (bx0 / width, bx1 / width, 1.0 - by1 / height, 1.0 - by0 / height)
        if spec['crop'] != expected:
            raise ValueError('crop border does not match tile bounds')
        cores.append((x0, y0, x1, y1))
    # Exact nonoverlapping core partition. Bounding boxes are small and bounded by MAX_PIXELS.
    owner = bytearray(width * height)
    for x0, y0, x1, y1 in cores:
        for y in range(y0, y1):
            start = y * width + x0
            if any(owner[start:start + x1 - x0]):
                raise ValueError('tile cores overlap')
            owner[start:start + x1 - x0] = b'\1' * (x1 - x0)
    if not all(owner):
        raise ValueError('tile cores do not cover the image')
    return ids


def stitch_tiles(width, height, plan, tiles):
    """Stitch ``{'tile_id', 'rgba'}`` byte payloads in any order.

    Feather weights rise linearly from each tile's clipped outer edge to its
    exact core. Where all contributing RGBA samples agree, the original byte
    sample is copied exactly instead of passing through floating point.
    """
    width = _integer(width, 'width', 1)
    height = _integer(height, 'height', 1)
    if width * height > MAX_PIXELS or width * height * 50 > MAX_WORKING_BYTES:
        raise ValueError('image exceeds the reconstruction budget')
    expected = _checked_plan(width, height, plan)
    if not isinstance(tiles, (list, tuple)) or len(tiles) != len(expected):
        raise ValueError('tile inventory is incomplete or has extras')
    by_id = {}
    spec_by_id = {spec['tile_id']: spec for spec in plan}
    for tile in tiles:
        if not isinstance(tile, dict) or set(tile) != {'tile_id', 'rgba'}:
            raise ValueError('malformed tile payload')
        tid, rgba = tile['tile_id'], tile['rgba']
        if tid not in expected or tid in by_id:
            raise ValueError('foreign or duplicate tile')
        spec = spec_by_id[tid]
        x0, y0, x1, y1 = spec['bounds']
        if not isinstance(rgba, (bytes, bytearray, memoryview)) or len(rgba) != (x1 - x0) * (y1 - y0) * 4:
            raise ValueError('tile is not the expected RGBA extent')
        by_id[tid] = bytes(rgba)

    # Five float64 values per pixel (four channels and total weight) plus
    # byte buffers. The planning budget accounts for this workspace.
    output = bytearray(width * height * 4)
    sums = array('d', [0.0]) * (width * height * 5)
    first = bytearray(width * height * 4)
    seen = bytearray(width * height)
    differs = bytearray(width * height)
    for tid, spec in spec_by_id.items():
        bx0, by0, bx1, by1 = spec['bounds']
        cx0, cy0, cx1, cy1 = spec['core']
        tile = by_id[tid]
        tw = bx1 - bx0
        for y in range(by0, by1):
            dy = 1.0 if cy0 <= y < cy1 else 1.0 / (min(abs(y - cy0), abs(y - (cy1 - 1))) + 1)
            for x in range(bx0, bx1):
                dx = 1.0 if cx0 <= x < cx1 else 1.0 / (min(abs(x - cx0), abs(x - (cx1 - 1))) + 1)
                weight = dx * dy
                pixel_index = y * width + x
                out_at = pixel_index * 4
                tile_at = ((y - by0) * tw + x - bx0) * 4
                sample = tile[tile_at:tile_at + 4]
                if not seen[pixel_index]:
                    first[out_at:out_at + 4] = sample
                    seen[pixel_index] = 1
                elif first[out_at:out_at + 4] != sample:
                    differs[pixel_index] = 1
                sum_at = pixel_index * 5
                for channel in range(4):
                    sums[sum_at + channel] += sample[channel] * weight
                sums[sum_at + 4] += weight
    for pixel_index, was_seen in enumerate(seen):
        if not was_seen:
            raise ValueError('tile bounds leave an uncovered image pixel')
        at = pixel_index * 4
        if differs[pixel_index]:
            sum_at = pixel_index * 5
            total = sums[sum_at + 4]
            for channel in range(4):
                value = sums[sum_at + channel] / total
                output[at + channel] = max(0, min(255, int(math.floor(value + 0.5))))
        else:
            output[at:at + 4] = first[at:at + 4]
    return bytes(output)


def decode_png(path, *, width, height, max_bytes=1024**3, memory_bytes=MAX_WORKING_BYTES):
    """Verify/decode an RGBA PNG through Render3D's independent decoder."""
    from render3d_verify import decode_image
    _, pixels = decode_image(Path(path),
        output=dict(format='png', bit_depth=8, color_space='srgb', alpha='straight', passes=['combined']),
        resolution=[width, height], max_bytes=max_bytes, memory_bytes=memory_bytes)
    return bytes(channel for y in range(height) for x in range(width)
                 for channel in (round(pixels['R'][y, x] * 255), round(pixels['G'][y, x] * 255),
                                 round(pixels['B'][y, x] * 255), round(pixels['A'][y, x] * 255)))
