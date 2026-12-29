#!/usr/bin/env python3
"""Offline nine-slice packer.

Call pack_nineslice(source, destination, margins=None, padding=None). Sides are
(left, top, right, bottom), either a four-tuple or a mapping. Padding defaults
to the margins. Automatic detection selects the unique longest run of identical
whole columns and rows on each axis. A run must contain at least two pixels and
have pixels on both sides; uniform images, ties and absent runs need explicit
margins. This conservative rule cannot infer artistic intent.
ICC-tagged PNGs must have RGB pixels (or a palette) and a readable RGB ICC profile;
ICC-tagged grayscale images and incompatible profiles are rejected.
PNG gamma, chromaticity and sRGB rendering intent are retained.
PNGs with cICP or 16-bit samples are rejected to avoid color or precision loss.

SVG dimensions must be whole pixels at 1x. The 200x80 and 420x160 previews
grow as needed to leave at least one and two stretch pixels respectively
on each axis.

The destination must be new, with an existing parent that supports secure
pinning and exclusive rename. Private staging leaves an empty .nineslice-*
wrapper beside the output so cleanup never removes a replacement directory.
The metadata records CSS slices in top, right,
bottom, left order. Append the CSS keyword "fill" when css.fill is true.
Godot/Android values are recorded by side name. Preview corners are
copied without resampling; the other five regions use nearest-neighbor scaling.
"""
from __future__ import annotations

import errno
from functools import partial
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import struct
import zlib

from PIL import Image, ImageCms, UnidentifiedImageError
from PIL.PngImagePlugin import PngInfo

from atomic_publish import pinned_directory_fd, private_stage_fd, rename_no_replace_at, windows_private_stage
from rig_errors import open_payload
from vector_svg import load_svg, rasterize

SIDES = ('left', 'top', 'right', 'bottom')
MAX_BYTES = 16 * 1024 * 1024
MAX_SIDE = 16384
MAX_PIXELS = 2 ** 24
PREVIEWS = ((200, 80), (420, 160))


def _size(size):
    if (len(size) != 2 or any(type(v) is not int or not 0 < v <= MAX_SIDE for v in size)
            or size[0] * size[1] > MAX_PIXELS):
        raise ValueError('Dimensions exceed the supported whole-pixel size.')


def _sides(value, size, name):
    if isinstance(value, dict):
        if set(value) != set(SIDES):
            raise ValueError(f'{name} must specify left, top, right and bottom.')
        value = tuple(value[side] for side in SIDES)
    elif isinstance(value, (tuple, list)) and len(value) == 4:
        value = tuple(value)
    else:
        raise ValueError(f'{name} must have four sides.')
    if (any(type(v) is not int or v < 0 for v in value)
            or value[0] + value[2] >= size[0] or value[1] + value[3] >= size[1]):
        raise ValueError(f'{name} must be nonnegative whole pixels and leave an interior pixel.')
    return value


def _png_for_decode(data):
    # Pillow merges arbitrary text keywords into image.info, even during
    # pixel loading. Omit text on both sides of IDAT before decoding.
    offset = 8
    start = 0
    filtered = bytearray()
    before_idat = True
    transparency = None
    while offset + 12 <= len(data):
        length, kind = struct.unpack_from('>I4s', data, offset)
        end = offset + 12 + length
        if end > len(data):
            raise ValueError('Truncated PNG chunk.')
        if kind == b'cICP':
            raise ValueError('PNG cICP color declarations are not supported.')
        if kind == b'IDAT':
            before_idat = False
        if kind == b'tRNS' and before_idat:
            transparency = data[offset + 8:end - 4]
        if kind in (b'tEXt', b'zTXt', b'iTXt'):
            crc, = struct.unpack_from('>I', data, end - 4)
            if zlib.crc32(data[offset + 4:end - 4]) != crc:
                raise ValueError('Invalid PNG text checksum.')
            filtered.extend(data[start:offset])
            start = end
        if kind == b'IEND':
            break
        offset = end
    if start:
        filtered.extend(data[start:])
        data = filtered
    return data, transparency


def _prepare_png_conversion(data, info, transparency):
    # Read IHDR because Pillow can discard low bytes and create false stretch bands.
    depth, color_type = data[24:26]
    if depth == 16:
        raise ValueError('16-bit PNG samples are not supported.')
    # Pillow can mistake a palette alpha table ending in 0x0a for a
    # single transparent index. Restore every entry before conversion.
    if color_type == 3 and transparency is not None:
        info['transparency'] = transparency
    # Pillow expands 2- and 4-bit gray pixels to L but keeps the original
    # tRNS sample. Match the expanded pixels before converting to RGBA.
    if color_type == 0 and depth in (2, 4) and 'transparency' in info:
        maximum = (1 << depth) - 1
        if info['transparency'] <= maximum:
            info['transparency'] *= 255 // maximum


def _png_icc_profile(data, info):
    """Return a parsed RGB profile compatible with the original PNG pixels."""
    if 'icc_profile' not in info:
        return None
    profile = info['icc_profile']
    if not profile:  # Pillow returns None for a broken iCCP stream.
        raise ValueError('Cannot read the PNG ICC profile.')
    try:
        parsed = ImageCms.ImageCmsProfile(io.BytesIO(profile))
    except (ImageCms.PyCMSError, OSError, TypeError, ValueError) as exc:
        raise ValueError('Cannot read the PNG ICC profile.') from exc
    # Pillow expands 16-bit gray+alpha to RGBA. Check IHDR before conversion.
    color_type = data[25]
    if data[12:16] != b'IHDR' or color_type not in (2, 3, 6) or parsed.profile.xcolor_space.strip() != 'RGB':
        raise ValueError('PNG ICC profile must match RGB or palette pixels.')
    return parsed


def _load(source):
    try:
        if not stat.S_ISREG(os.lstat(source).st_mode):
            raise ValueError('Source must be a regular file.')
        source = Path(source)
        source = Path(os.path.realpath(source.parent, strict=True)) / source.name
    except OSError as exc:
        raise ValueError('Cannot read the source file.') from exc
    if source.suffix.lower() == '.svg':
        document = load_svg(source)
        # The rasterizer rounds up, and even the float viewport can hide fractions.
        if any(side.denominator != 1 for side in document._exact_size):
            raise ValueError('SVG dimensions must have whole-pixel values at 1x.')
        image = rasterize(document)
    elif source.suffix.lower() == '.png':
        try:
            with open_payload(source.parent, source.name) as (stream, _):
                data = stream.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError('PNG file exceeds the byte limit.')
            data, transparency = _png_for_decode(data)
            with Image.open(io.BytesIO(data), formats=['PNG']) as png:
                _size(png.size)
                if getattr(png, 'n_frames', 1) != 1:
                    raise ValueError('Animated PNG is not supported.')
                _png_icc_profile(data, png.info)
                _prepare_png_conversion(data, png.info, transparency)
                image = png.convert('RGBA')
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError('Cannot read the PNG.') from exc
    else:
        raise ValueError('Source must be a PNG or SVG.')
    _size(image.size)
    return image


def _band(image, axis):
    length = image.size[axis]
    # Transpose once so each whole column can be compared as a row.
    scan = image.transpose(Image.Transpose.TRANSPOSE) if axis == 0 else image
    raw = scan.tobytes()
    stride = scan.width * 4
    runs = []
    start = 0
    for index in range(1, length + 1):
        if index == length or raw[(index-1)*stride:index*stride] != raw[index*stride:(index+1)*stride]:
            if index - start >= 2:
                runs.append((start, index))
            start = index
    if not runs:
        raise ValueError('No reliable uniform interior stretch band; supply explicit margins.')
    longest = max(end - start for start, end in runs)
    best = [(start, end) for start, end in runs if end - start == longest]
    if len(best) != 1 or best[0][0] == 0 or best[0][1] == length:
        raise ValueError('No reliable uniform interior stretch band; supply explicit margins.')
    return best[0]


def detect_margins(image):
    """Return detected (left, top, right, bottom), or explain why detection failed."""
    _size(image.size)
    image = image.convert('RGBA')
    left, xend = _band(image, 0)
    top, yend = _band(image, 1)
    return left, top, image.width - xend, image.height - yend


def stretch(image, margins, size):
    """Stretch the five non-corner slices to size, preserving every corner pixel."""
    _size(image.size)
    _size(size)
    left, top, right, bottom = _sides(margins, image.size, 'margins')
    _sides((left, top, right, bottom), size, 'margins')
    xs = (0, left, image.width - right, image.width)
    ys = (0, top, image.height - bottom, image.height)
    xd = (0, left, size[0] - right, size[0])
    yd = (0, top, size[1] - bottom, size[1])
    out = Image.new('RGBA', size)
    image = image.convert('RGBA')
    for y in range(3):
        for x in range(3):
            sw, sh = xs[x+1] - xs[x], ys[y+1] - ys[y]
            dw, dh = xd[x+1] - xd[x], yd[y+1] - yd[y]
            if not sw or not sh or not dw or not dh:
                continue
            part = image.crop((xs[x], ys[y], xs[x+1], ys[y+1]))
            if (sw, sh) != (dw, dh):
                part = part.resize((dw, dh), Image.Resampling.NEAREST)
            out.paste(part, (xd[x], yd[y]))
    return out


def _ninepatch(image, margins, padding):
    w, h = image.size
    left, top, right, bottom = margins
    pl, pt, pr, pb = padding
    out = Image.new('RGBA', (w + 2, h + 2))
    out.paste(image, (1, 1))
    black = (0, 0, 0, 255)
    for x in range(left, w-right):
        out.putpixel((x+1, 0), black)
    for y in range(top, h-bottom):
        out.putpixel((0, y+1), black)
    for x in range(pl, w-pr):
        out.putpixel((x+1, h+1), black)
    for y in range(pt, h-pb):
        out.putpixel((w+1, y+1), black)
    return out


def _png_options(info):
    chunks = PngInfo()
    # Restore PNG's fixed-point values from Pillow's decoded floats.
    if 'gamma' in info:
        chunks.add(b'gAMA', struct.pack('>I', round(info['gamma'] * 100000)))
    if 'chromaticity' in info:
        values = (round(value * 100000) for value in info['chromaticity'])
        chunks.add(b'cHRM', struct.pack('>8I', *values))
    if 'srgb' in info and 'icc_profile' not in info:
        chunks.add(b'sRGB', bytes([info['srgb']]))
    return {'pnginfo': chunks, 'icc_profile': info.get('icc_profile')}


def _pack_files(image, margins, padding, previews, meta):
    options = _png_options(image.info)

    def encode(pixels):
        with io.BytesIO() as buffer:
            pixels.save(buffer, format='PNG', **options)
            return buffer.getvalue()

    yield 'frame.png', encode(image)
    yield 'frame.9.png', encode(_ninepatch(image, margins, padding))
    for size, filename in zip(previews, meta['previews']):
        yield filename, encode(stretch(image, margins, size))
    yield 'metadata.json', (json.dumps(meta, indent=2) + '\n').encode('utf-8')


def _write_and_verify(files, payload, open_file):
    # Keep only digests between writes. Read back the whole pack after the last encoder runs.
    expected = {}
    for name, data in files:
        expected[name] = len(data), hashlib.sha256(data).digest()
        with open_file(name, 'xb') as stream:
            stream.write(data)
        del data
    for name, (size, digest) in expected.items():
        with open_file(name, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_size != size
                    or hashlib.file_digest(stream, 'sha256').digest() != digest):
                raise OSError(errno.EIO, 'Staged file differs from the generated bytes.', name)
    if set(os.listdir(payload)) != expected.keys():
        raise OSError(errno.EIO, 'Staged nine-slice inventory changed.')


def _publish(parent, destination, files):
    if os.name == 'nt':
        with windows_private_stage(parent.path, prefix='.nineslice-') as stage:
            _write_and_verify(files, stage.path, lambda name, mode: (stage.path / name).open(mode))
            stage.publish_to(destination)
        return

    with private_stage_fd(parent, prefix='.nineslice-') as stage:
        os.mkdir('payload', dir_fd=stage)
        payload = os.open('payload', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=stage)
        try:
            def open_at(name, flags):
                return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o666, dir_fd=payload)

            _write_and_verify(files, payload, partial(io.open, opener=open_at))
            named = os.stat('payload', dir_fd=stage, follow_symlinks=False)
            if not os.path.samestat(named, os.fstat(payload)):
                raise OSError(errno.ESTALE, 'Staged nine-slice directory changed.')
            rename_no_replace_at(stage, 'payload', parent, destination.name)
        finally:
            os.close(payload)


def pack_nineslice(source, destination, *, margins=None, padding=None):
    """Write two previews, a source PNG, Android nine-patch and metadata JSON."""
    destination = Path(destination)
    if os.name == 'nt':
        from atomic_windows import pinned_directory, validate_destination
        destination = validate_destination(destination)
    else:
        pinned_directory = pinned_directory_fd
    with pinned_directory(destination.parent) as parent:
        return _pack(source, destination, parent, margins, padding)


def _pack(source, destination, parent, margins, padding):
    image = _load(source)
    margins = _sides(detect_margins(image) if margins is None else margins, image.size, 'margins')
    padding = _sides(margins if padding is None else padding, image.size, 'padding')
    # Validate every output before making the destination.
    left, top, right, bottom = margins
    # Keep previews distinct even when both defaults are smaller than the borders.
    previews = [(max(w, left + right + interior), max(h, top + bottom + interior))
                for interior, (w, h) in enumerate(PREVIEWS, start=1)]
    for size in previews:
        _size(size)
    _size((image.width + 2, image.height + 2))
    named = dict(zip(SIDES, margins))
    content = dict(zip(SIDES, padding))
    meta = dict(source_size=list(image.size), margins=named, padding=content,
                css=dict(source='frame.png', border_image_slice=[margins[i] for i in (1, 2, 3, 0)],
                         fill=True, border_image_repeat='stretch'),
                godot4=dict(texture='frame.png', texture_margin=named, content_margin=content),
                ninepatch=dict(file='frame.9.png', stretch=named, padding=content),
                previews=[f'preview-{w}x{h}.png' for w, h in previews])
    _publish(parent, destination, _pack_files(image, margins, padding, previews, meta))
    return meta
