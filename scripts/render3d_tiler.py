#!/usr/bin/env python3
"""Split one Cycles frame into overlapping tiles, checkpoint them and stitch them.

This module plans tile regions, verifies and stores finished tiles, and blends
them into one PNG or EXR. It never starts Blender: a trusted worker renders each
job, calling ``apply_tile`` inside Blender. Coordinates count from the top left.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import errno
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import zlib

from render3d_contracts import MAX_FILE_BYTES, Render3DError, definitions, require, validate, _validator
from rig_contracts import arr, obj, ref
from rig_errors import (MAX_JSON_BYTES, RigError, atomic_bytes, atomic_json, decode_json, finite_json,
                        object_hash, open_payload, safe_path, sha256)

MAX_SPLITS = 64
MAX_TILES = 1024
MAX_OVERLAP = 1024
# A 32-bit float RGBA tile of this size still fits MAX_FILE_BYTES uncompressed.
MAX_TILE_PIXELS = 4000 * 4000
# Stitching holds one row of tiles as float32: at most 1 GiB of RGBA samples.
MAX_ROW_PIXELS = 64 * 1024**2
PLAN = 'plan.json'


@contextmanager
def _translate(category):
    """Report shared file, decoder and system failures through the Render3D taxonomy."""
    try:
        yield
    except RigError as exc:
        raise Render3DError(category, str(exc), path=exc.report['asset'] or '') from exc
    except OSError as exc:
        full = exc.errno in (errno.ENOSPC, getattr(errno, 'EDQUOT', errno.ENOSPC))
        raise Render3DError('storage-exhaustion' if full else category, str(exc)) from exc


# Contracts

@lru_cache(maxsize=1)
def _documents():
    shared = definitions()
    digest = shared['FileRef']['properties']['sha256']
    count = dict(type='integer', minimum=0, maximum=2**31 - 1)
    pixel = dict(type='integer', minimum=0, maximum=16384)
    fraction = dict(type='number', minimum=0, maximum=1)
    split = dict(type='integer', minimum=1, maximum=MAX_SPLITS)
    extensions = arr(obj(dict(namespace=shared['Identity']['properties']['id'], payload=ref('FileRef'))), 0, 32)

    def document(kind, fields):
        fields = dict(schema_version={'type': 'integer', 'const': 1}, kind={'const': 'render3d-' + kind}, **fields)
        return obj(dict(fields, extensions=extensions), list(fields))

    tile = obj(dict(index=count, column=count, row=count, core=arr(pixel, 4, 4), region=arr(pixel, 4, 4),
                    border=obj(dict(min_x=fraction, max_x=fraction, min_y=fraction, max_y=fraction)),
                    path=dict(type='string', minLength=1, maxLength=1024)))
    return {'tile-plan': document('tile-plan', dict(
                source_sha256=digest, frame=count, settings=ref('RenderSettings'), grid=arr(split, 2, 2),
                overlap_px=dict(type='integer', minimum=0, maximum=MAX_OVERLAP),
                tiles=arr(tile, 1, MAX_TILES), plan_sha256=digest)),
            'tile-checkpoint': document('tile-checkpoint', dict(
                plan_sha256=digest, index=count, file=ref('FileRef')))}


def schemas():
    """Fresh Draft 2020-12 schemas; callers cannot mutate the canonical definitions."""
    uses = {'tile-plan': ('FileRef', 'RenderSettings'), 'tile-checkpoint': ('FileRef',)}
    return {f'render3d-{name}.schema.json': deepcopy({
        '$schema': 'https://json-schema.org/draft/2020-12/schema', 'title': f'Render3D {name} v1',
        '$defs': {key: definitions()[key] for key in uses[name]}, **document})
        for name, document in _documents().items()}


@lru_cache(maxsize=2)
def _document_validator(name):
    # Reuse the Render3D validator class: it rejects 1.0 where an integer is due.
    # (evolve() would pick the standard class again from "$schema".)
    return type(_validator('RenderSettings'))(schemas()[f'render3d-{name}.schema.json'])


def _check_schema(value, name):
    finite_json(value)
    error = next(iter(_document_validator(name).iter_errors(value)), None)
    require(error is None, 'invalid-input', error.message if error else '')


# Planning

def _border(low, high, size):
    """Blender border fractions that select exactly the pixels low..high.

    Blender stores a border as float32 and truncates ``fraction * size``. For most
    sizes the plain ratio then lands one pixel low at some edges. Aiming a quarter
    pixel inside the wanted pixel absorbs the rounding.
    """
    return [edge / size if edge in (0, size) else (edge + 0.25) / size for edge in (low, high)]


def _layout(settings, grid, overlap):
    """The one tile list these values allow; validation recomputes and compares it."""
    require(settings['engine'] == 'cycles', 'unsupported-feature', 'Tiled rendering supports Cycles only.')
    output = settings['output']
    require(output['passes'] == ['combined'], 'unsupported-feature', 'Tiled rendering supports the combined pass only.')
    require(output['format'] == 'png' or settings['exposure'] == 0, 'unsupported-feature',
            'Scene-linear EXR tiles cannot apply a display exposure.')
    require(overlap > 0 or not settings['denoise'] or grid == [1, 1], 'invalid-input',
            'Denoised tiles need overlap_px above zero, or their borders stay visible.')
    axes = []
    for size, parts in zip(settings['resolution'], grid):
        edges = [i * size // parts for i in range(parts + 1)]
        smallest = min(high - low for low, high in zip(edges, edges[1:]))
        # At twice the overlap, no pixel is ever shared by three tiles of one axis.
        require(smallest >= max(1, 2 * overlap if parts > 1 else 1), 'invalid-input',
                'Every tile must be at least twice as wide and high as overlap_px.')
        axes.append([((low, high), (max(0, low - overlap) if low else 0, min(size, high + overlap)))
                     for low, high in zip(edges, edges[1:])])
    columns, rows = axes
    require(len(columns) * len(rows) <= MAX_TILES, 'invalid-input', f'Use at most {MAX_TILES} tiles.')
    width, height = settings['resolution']
    tiles = []
    for row, ((top, bottom), (y0, y1)) in enumerate(rows):
        require(width * (y1 - y0) <= MAX_ROW_PIXELS, 'invalid-input', 'One row of tiles is too large; use more rows.')
        for column, ((left, right), (x0, x1)) in enumerate(columns):
            require((x1 - x0) * (y1 - y0) <= MAX_TILE_PIXELS, 'invalid-input',
                    f'A tile exceeds {MAX_TILE_PIXELS} pixels; use a finer grid.')
            index = len(tiles)
            min_x, max_x = _border(x0, x1, width)
            min_y, max_y = _border(height - y1, height - y0, height)  # Blender counts rows from the bottom.
            tiles.append(dict(index=index, column=column, row=row, core=[left, top, right, bottom],
                              region=[x0, y0, x1, y1], border=dict(min_x=min_x, max_x=max_x, min_y=min_y, max_y=max_y),
                              path=f"tiles/tile-{index:04d}.{output['format']}"))
    return tiles


def _check_layout(plan):
    require(plan['tiles'] == _layout(plan['settings'], plan['grid'], plan['overlap_px'])
            and object_hash({k: v for k, v in plan.items() if k != 'plan_sha256'}) == plan['plan_sha256'],
            'invalid-input', 'Tile plan was altered; create it again from its settings.')


def validate_plan(plan):
    with _translate('invalid-input'):
        _check_schema(plan, 'tile-plan')
        validate(plan['settings'], 'RenderSettings')
        _check_layout(plan)
    return plan


def tile_plan(settings, source_sha256, grid, overlap_px, *, frame=1, extensions=None):
    """Plan ``grid`` = [columns, rows] tiles of the frame described by RenderSettings.

    ``source_sha256`` identifies everything else the pixels depend on, such as the
    .blend file or a frozen snapshot, so tiles of a changed scene are never reused.
    """
    plan = dict(schema_version=1, kind='render3d-tile-plan', source_sha256=source_sha256, frame=frame,
                settings=deepcopy(settings), grid=grid, overlap_px=overlap_px,
                **({} if extensions is None else dict(extensions=deepcopy(extensions))))
    with _translate('invalid-input'):
        # Check the inputs before doing arithmetic with them.
        _check_schema(dict(plan, plan_sha256='0' * 64, tiles=[dict(index=0, column=0, row=0, core=[0] * 4,
            region=[0] * 4, border=dict(min_x=0, max_x=0, min_y=0, max_y=0), path='-')]), 'tile-plan')
        validate(settings, 'RenderSettings')
    plan['tiles'] = _layout(settings, grid, overlap_px)
    plan['plan_sha256'] = object_hash(plan)
    return validate_plan(plan)


def apply_tile(scene, plan, index):
    """Configure a trusted Blender 4.5 scene to render exactly one planned tile.

    Run this inside Blender, then set ``scene.render.filepath`` and render. It
    replaces the scene's output settings. It needs neither jsonschema nor NumPy.
    """
    _check_layout(plan)
    require(type(index) is int and 0 <= index < len(plan['tiles']), 'invalid-input', 'Unknown tile index.')
    settings, tile, render, cycles = plan['settings'], plan['tiles'][index], scene.render, scene.cycles
    editor = scene.sequence_editor
    require(not (scene.use_nodes and render.use_compositing) and not render.use_multiview
            and not (render.use_sequencer and editor and len(editor.strips)), 'unsupported-feature',
            'Compositing, sequencer strips and multiview see whole frames; apply them after stitching.')
    if settings['device_policy'] == 'gpu-required':
        import bpy
        preferences = bpy.context.preferences.addons['cycles'].preferences
        require(preferences.compute_device_type != 'NONE' and any(d.use and d.type != 'CPU' for d in preferences.devices),
                'device-initialization', 'Enable a Cycles GPU device in the worker before applying a tile.')
    scene.frame_set(plan['frame'])
    render.engine = 'CYCLES'
    render.resolution_x, render.resolution_y = settings['resolution']
    render.resolution_percentage = 100
    render.use_border = render.use_crop_to_border = True
    for name, value in tile['border'].items():
        setattr(render, 'border_' + name, value)
    render.use_stamp = False
    # Dither noise follows the cropped image, so it would differ from tile to tile.
    render.dither_intensity = 0
    output = settings['output']
    render.film_transparent = output['alpha'] == 'straight'
    image = render.image_settings
    image.file_format = 'PNG' if output['format'] == 'png' else 'OPEN_EXR'
    image.color_mode = 'RGBA' if output['alpha'] == 'straight' else 'RGB'
    image.color_depth = str(output['bit_depth'])
    if output['format'] == 'exr':
        image.exr_codec = 'ZIP'
    view = scene.view_settings
    view.view_transform = {'standard': 'Standard', 'agx': 'AgX'}[settings['view_transform']]
    view.look, view.exposure, view.gamma, view.use_curve_mapping = 'None', settings['exposure'], 1, False
    cycles.device = 'CPU' if settings['device_policy'] == 'cpu' else 'GPU'
    cycles.samples, cycles.seed, cycles.use_animated_seed = settings['samples'], settings['seed'], False
    # Adaptive sampling looks at neighbouring pixels and a time limit at the clock;
    # either would make a tile differ from the same pixels of a whole render.
    cycles.use_adaptive_sampling, cycles.time_limit = False, 0
    cycles.use_denoising = settings['denoise']


# Tile images

def _channels(plan):
    return 4 if plan['settings']['output']['alpha'] == 'straight' else 3


def _decode_png(payload, size, channels, depth):
    import numpy as np
    from PIL import Image
    from rig_import import _decode_texture
    require(payload[:8] == b'\x89PNG\r\n\x1a\n' and payload[12:16] == b'IHDR' and len(payload) >= 33,
            'corrupt-output', 'Tile is not a PNG image.')
    require(struct.unpack_from('>IIBBBBB', payload, 16) == (*size, depth, 2 if channels == 3 else 6, 0, 0, 0),
            'corrupt-output', 'Tile size, bit depth or channels differ from its job.')
    # The shared strict check covers chunk checksums, raster length and trailing data.
    _decode_texture(payload, dict(source_bytes=MAX_FILE_BYTES, memory_bytes=1024**3))

    def raster(layout=None):
        with Image.open(io.BytesIO(payload)) as image:
            if layout:
                image.tile = [(*image.tile[0][:3], layout)]
            return np.asarray(image)

    mode = 'RGB' if channels == 3 else 'RGBA'
    if depth == 8:
        return raster().astype(np.float32)
    # Pillow keeps one byte of each 16-bit sample. Reading the samples as big-endian
    # and then as little-endian yields the high bytes and the low bytes.
    return raster(mode + ';16B').astype(np.float32) * 256 + raster(mode + ';16L')


def _decode(plan, index, payload):
    """Float32 samples of one verified tile: PNG code values or linear EXR values."""
    import numpy as np
    x0, y0, x1, y1 = plan['tiles'][index]['region']
    size, channels, output = (x1 - x0, y1 - y0), _channels(plan), plan['settings']['output']
    with _translate('corrupt-output'):
        if output['format'] == 'png':
            return _decode_png(payload, size, channels, output['bit_depth'])
        from lookdev_textures import Limits, _exr
        # The pixel limit equals the expected size, so a larger header never allocates.
        pixels, found, depth = _exr(payload, Limits(encoded_bytes=MAX_FILE_BYTES, pixels=size[0] * size[1],
                                                    working_bytes=4 * 1024**3))
        require(pixels.shape[:2] == size[::-1] and (found, depth) == (channels, output['bit_depth']),
                'corrupt-output', 'Tile size, bit depth or channels differ from its job.')
        require(np.isfinite(pixels).all(), 'corrupt-output', 'Tile contains infinite or undefined samples.')
        return pixels[:, :, :channels]


# Checkpoints

def _read(work, name, limit):
    # Resolve first: the shared reader refuses links, such as macOS's /tmp, on the way to the root.
    with open_payload(Path(work).resolve(), name) as (stream, info):
        require(info.st_size <= limit, 'corrupt-output', 'File exceeds its byte limit.', path=name)
        return stream.read(limit + 1)


def open_work(work, plan=None):
    """Create a work directory for a plan, or reopen one that holds the same plan."""
    work = Path(work)
    with _translate('invalid-input'):
        if plan is not None:
            validate_plan(plan)
            if not (work / PLAN).exists():
                (work / 'tiles').mkdir(parents=True, exist_ok=True)
                atomic_json(safe_path(work, PLAN), plan)
        stored = validate_plan(decode_json(_read(work, PLAN, MAX_JSON_BYTES)))
    require(plan is None or stored == plan, 'stale-cache', 'This directory holds tiles of a different plan.',
            remediation='Choose a new work directory for changed settings or sources.')
    return stored


def _receipt(tile):
    return tile['path'].rsplit('.', 1)[0] + '.json'


def _verified_tile(work, plan, index):
    """Exact bytes of a finished tile, or an error when it is absent, stale or changed."""
    tile = plan['tiles'][index]
    receipt = decode_json(_read(work, _receipt(tile), MAX_JSON_BYTES))
    _check_schema(receipt, 'tile-checkpoint')
    payload = _read(work, tile['path'], MAX_FILE_BYTES)
    require((receipt['plan_sha256'], receipt['index']) == (plan['plan_sha256'], index)
            and receipt['file'] == dict(path=tile['path'], sha256=hashlib.sha256(payload).hexdigest(),
                                        bytes=len(payload)),
            'stale-cache', 'Tile does not match its checkpoint.', path=tile['path'])
    return payload


def status(work, plan=None):
    """Re-hash every checkpoint; a damaged or foreign tile counts as pending."""
    plan = open_work(work, plan)
    complete, damaged = [], []
    for tile in plan['tiles']:
        try:
            _verified_tile(work, plan, tile['index'])
            complete.append(tile['index'])
        except (Render3DError, RigError, OSError):
            if os.path.lexists(Path(work) / _receipt(tile)):
                damaged.append(tile['index'])
    return dict(plan_sha256=plan['plan_sha256'], tiles=len(plan['tiles']), complete=complete,
                pending=[t['index'] for t in plan['tiles'] if t['index'] not in set(complete)], damaged=damaged)


def checkpoint(work, index, image):
    """Decode one rendered tile and store it; the receipt is written last."""
    plan = open_work(work)
    require(type(index) is int and 0 <= index < len(plan['tiles']), 'invalid-input', 'Unknown tile index.')
    tile, image = plan['tiles'][index], Path(image)
    with _translate('missing-asset'):
        payload = _read(image.parent, image.name, MAX_FILE_BYTES)
    _decode(plan, index, payload)
    receipt = dict(schema_version=1, kind='render3d-tile-checkpoint', plan_sha256=plan['plan_sha256'], index=index,
                   file=dict(path=tile['path'], sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload)))
    with _translate('invalid-input'):
        atomic_bytes(safe_path(work, tile['path']), payload)
        atomic_json(safe_path(work, _receipt(tile)), receipt)
    return receipt


def render_tiles(work, plan, render):
    """Render every pending tile, keeping each finished one if a later tile fails.

    ``render(plan, index, path)`` must write the tile image to ``path``.
    """
    before = status(work, plan)
    for index in before['pending']:
        with tempfile.TemporaryDirectory(prefix='.staging-', dir=work) as staging:
            path = Path(staging) / Path(plan['tiles'][index]['path']).name
            render(plan, index, path)
            checkpoint(work, index, path)
    return dict(plan_sha256=plan['plan_sha256'], rendered=before['pending'], reused=before['complete'])


# Stitching

def _ramp(count):
    """Smoothstep weights of the later tile across an overlap; they mirror to 1 - w."""
    import numpy as np
    t = (np.arange(count) + 0.5) / count
    return t * t * (3 - 2 * t)


def _blend(first, second, weight, straight):
    """Cross-fade two float32 tiles; equal samples stay equal after rounding to the format."""
    import numpy as np
    a, b = first.astype(np.float64), second.astype(np.float64)
    mixed = a + (b - a) * weight
    if straight and a.shape[2] == 4:
        # Straight-alpha colour counts only as far as it is opaque.
        colour = a[..., :3] * a[..., 3:] * (1 - weight) + b[..., :3] * b[..., 3:] * weight
        np.divide(colour, mixed[..., 3:], out=mixed[..., :3], where=mixed[..., 3:] > 0)
    return mixed.astype(np.float32)


def _bands(plan, read):
    """Yield finished rows from top to bottom while holding one row of tiles."""
    import numpy as np
    columns, _ = plan['grid']
    width, straight = plan['settings']['resolution'][0], plan['settings']['output']['format'] == 'png'
    rows = [plan['tiles'][i:i + columns] for i in range(0, len(plan['tiles']), columns)]
    carry = None
    for number, tiles in enumerate(rows):
        _, top, _, bottom = tiles[0]['region']
        strip = np.empty((bottom - top, width, _channels(plan)), np.float32)
        done = 0
        for tile in tiles:
            x0, _, x1, _ = tile['region']
            pixels, shared = read(tile['index']), done - x0
            if shared:
                strip[:, x0:done] = _blend(strip[:, x0:done], pixels[:, :shared],
                                           _ramp(shared)[None, :, None], straight)
            strip[:, done:x1] = pixels[:, shared:]
            done = x1
        if carry is not None and len(carry):
            strip[:len(carry)] = _blend(carry, strip[:len(carry)], _ramp(len(carry))[:, None, None], straight)
        keep = (rows[number + 1][0]['region'][1] if number + 1 < len(rows) else bottom) - top
        yield strip[:keep]
        carry = strip[keep:].copy()


def _write_png(stream, bands, size, channels, depth):
    import numpy as np

    def chunk(kind, payload):
        stream.write(struct.pack('>I', len(payload)) + kind + payload
                     + struct.pack('>I', zlib.crc32(payload, zlib.crc32(kind))))

    stream.write(b'\x89PNG\r\n\x1a\n')
    chunk(b'IHDR', struct.pack('>IIBBBBB', *size, depth, 2 if channels == 3 else 6, 0, 0, 0))
    chunk(b'sRGB', b'\x00')
    packer, previous = zlib.compressobj(6), np.zeros((1, size[0] * channels * depth // 8), np.uint8)
    for band in bands:
        rows = np.rint(band).astype('>u2' if depth == 16 else np.uint8)
        rows = np.ascontiguousarray(rows).view(np.uint8).reshape(len(band), -1)
        filtered = np.full((len(rows), rows.shape[1] + 1), 2, np.uint8)  # PNG filter 2: difference to the row above.
        filtered[:, 1:] = rows - np.concatenate((previous, rows[:-1]))
        previous = rows[-1:].copy()
        for start in range(0, len(rows), 256):
            if data := packer.compress(filtered[start:start + 256].tobytes()):
                chunk(b'IDAT', data)
    chunk(b'IDAT', packer.flush())
    chunk(b'IEND', b'')


def _write_exr(stream, bands, size, channels, depth):
    """Single-part scanline OpenEXR 2 with ZIP compression (16 rows per block)."""
    import numpy as np
    width, height = size
    names, sample = ('ABGR' if channels == 4 else 'BGR'), ('<f2' if depth == 16 else '<f4')
    window = struct.pack('<4i', 0, 0, width - 1, height - 1)
    listing = b''.join(name.encode() + b'\0' + struct.pack('<iB3xii', 1 if depth == 16 else 2, 0, 1, 1)
                       for name in names) + b'\0'
    header = b'v/1\x01' + struct.pack('<I', 2)
    for name, kind, value in (('channels', 'chlist', listing), ('compression', 'compression', b'\x03'),
            ('dataWindow', 'box2i', window), ('displayWindow', 'box2i', window), ('lineOrder', 'lineOrder', b'\0'),
            ('pixelAspectRatio', 'float', struct.pack('<f', 1)), ('screenWindowCenter', 'v2f', struct.pack('<2f', 0, 0)),
            ('screenWindowWidth', 'float', struct.pack('<f', 1))):
        header += name.encode() + b'\0' + kind.encode() + b'\0' + struct.pack('<I', len(value)) + value
    stream.write(header + b'\0')
    table, offsets = stream.tell(), []
    stream.write(bytes(8 * ((height + 15) // 16)))
    order = ['RGBA'.index(name) for name in names]

    def block(rows):
        raw = rows[:, :, order].transpose(0, 2, 1).astype(sample).tobytes()
        shuffled = np.frombuffer(raw[::2] + raw[1::2], np.uint8)
        delta = shuffled.copy()
        delta[1:] = shuffled[1:] - shuffled[:-1] + np.uint8(128)
        packed = zlib.compress(delta.tobytes(), 6)
        packed = packed if len(packed) < len(raw) else raw
        offsets.append(stream.tell())
        stream.write(struct.pack('<iI', 16 * (len(offsets) - 1), len(packed)) + packed)

    rest = np.empty((0, width, channels), np.float32)
    for band in bands:
        rows = np.concatenate((rest, band))
        whole = len(rows) // 16 * 16
        for start in range(0, whole, 16):
            block(rows[start:start + 16])
        rest = rows[whole:]
    if len(rest):
        block(rest)
    stream.seek(table)
    stream.write(struct.pack(f'<{len(offsets)}Q', *offsets))


def stitch(work, destination):
    """Blend all verified tiles into one new image; an existing file is never replaced."""
    from atomic_publish import _rename_no_replace
    plan, destination = open_work(work), Path(destination)
    output, size = plan['settings']['output'], plan['settings']['resolution']
    require(destination.suffix.lower() == '.' + output['format'], 'invalid-input',
            'Destination suffix must match the planned format: .' + output['format'])
    require(not os.path.lexists(destination), 'ownership', 'Destination already exists.', path=destination.name)
    pending = status(work)['pending']
    require(not pending, 'incomplete-output', 'Tiles still to render: ' + ', '.join(map(str, pending)),
            remediation='Render the pending tiles, then stitch again.')

    def read(index):
        with _translate('stale-cache'):
            payload = _verified_tile(work, plan, index)
        return _decode(plan, index, payload)

    with _translate('invalid-input'):
        descriptor, staged = tempfile.mkstemp(prefix='.stitch-', suffix='.tmp', dir=destination.parent)
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                write = _write_png if output['format'] == 'png' else _write_exr
                write(stream, _bands(plan, read), size, _channels(plan), output['bit_depth'])
                stream.flush()
                os.fsync(stream.fileno())
            result = dict(plan_sha256=plan['plan_sha256'], resolution=list(size), format=output['format'],
                          bit_depth=output['bit_depth'], sha256=sha256(staged), bytes=os.path.getsize(staged))
            try:
                _rename_no_replace(staged, destination)
            except FileExistsError as exc:
                raise Render3DError('ownership', 'Destination already exists.', path=destination.name) from exc
        finally:
            Path(staged).unlink(missing_ok=True)
    return result


def _grid(text):
    columns, _, rows = text.lower().partition('x')
    return [int(columns), int(rows)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan', help='Create a work directory with one job per tile.')
    plan.add_argument('--settings', type=Path, required=True, help='RenderSettings JSON.')
    plan.add_argument('--source', type=Path, required=True, help='Scene file or snapshot.json the tiles are rendered from.')
    plan.add_argument('--grid', type=_grid, required=True, help='Columns by rows, for example 2x2.')
    plan.add_argument('--overlap', type=int, required=True, help='Extra pixels on every inner tile edge.')
    plan.add_argument('--frame', type=int, default=1, help='Blender frame number (default: 1).')
    progress = commands.add_parser('status', help='List finished and pending tiles.')
    store = commands.add_parser('checkpoint', help='Verify and store one rendered tile.')
    store.add_argument('--index', type=int, required=True)
    store.add_argument('--image', type=Path, required=True)
    join = commands.add_parser('stitch', help='Blend all finished tiles into one new image.')
    join.add_argument('--output', type=Path, required=True)
    for command in (plan, progress, store, join):
        command.add_argument('--work', type=Path, required=True, help='Work directory for this plan.')
    args = parser.parse_args(argv)
    try:
        with _translate('invalid-input'):
            if args.command == 'plan':
                settings = decode_json(_read(args.settings.parent, args.settings.name, MAX_JSON_BYTES))
                value = tile_plan(settings, sha256(args.source), args.grid, args.overlap, frame=args.frame)
                open_work(args.work, value)
                result = status(args.work)
            elif args.command == 'status':
                result = status(args.work)
            elif args.command == 'checkpoint':
                result = checkpoint(args.work, args.index, args.image)
            else:
                result = stitch(args.work, args.output)
        print(json.dumps(dict(ok=True, **result), indent=2, allow_nan=False))
        return 0
    except Render3DError as exc:
        print(json.dumps(dict(ok=False, error=exc.report), indent=2), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
