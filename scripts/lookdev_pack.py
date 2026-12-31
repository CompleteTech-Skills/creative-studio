"""Pack 8-bit data textures or flip normal-map green into a new PNG.

Prints a JSON receipt with input and output hashes to standard output. Scalar
inputs use their red channel; at least one input supplies the output dimensions.
Inputs must be PNG, JPEG or WebP. PNG inputs with compressed text or ICC metadata
are rejected to bound memory.
"""
import argparse
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import sys
import warnings

from lookdev_textures import DecodedTexture, Limits, decode_texture, encode_png, pack_channels
from rig_errors import RigError, require


def digest(data):
    return hashlib.sha256(data).hexdigest()


def jpeg_metadata_cost(data):
    """Walk length-delimited headers up to Pillow's first start of scan."""
    offset = 2  # after SOI
    cost = 0
    while offset < len(data):
        require(data[offset] == 0xff, 'TEXTURE_DECODE', 'Invalid JPEG marker.')
        while offset < len(data) and data[offset] == 0xff:
            offset += 1
        require(offset < len(data), 'TEXTURE_DECODE', 'Truncated JPEG marker.')
        marker = data[offset]
        offset += 1
        if marker == 0xda:
            return cost
        if marker == 0x01:  # TEM has no length field.
            continue
        # Only skip segments Pillow itself consumes by length. Reserved
        # extension markers have no handler and could hide later segments.
        has_length = (0xc0 <= marker <= 0xcf and marker != 0xc8
                      or 0xdb <= marker <= 0xef or marker == 0xfe)
        require(has_length and offset + 2 <= len(data),
                'TEXTURE_DECODE', 'Invalid JPEG header segment.')
        size = int.from_bytes(data[offset:offset + 2], 'big')
        require(2 <= size <= len(data) - offset, 'TEXTURE_DECODE', 'Invalid JPEG segment length.')
        if marker == 0xfe or 0xe0 <= marker <= 0xef:
            # Pillow retains COM and APP pairs in applist. Allow for the
            # marker name, tuple, list slot, payload and parsed metadata.
            # APP13 can also expand into a dictionary of Photoshop resources.
            cost += 512 + (16 if marker == 0xed else 4) * (size - 2)
        elif (0xc0 <= marker <= 0xcf and marker not in (0xc4, 0xcc)) or marker == 0xde:
            # Frame headers add a tuple per three-byte component after
            # the length field and six fixed bytes.
            cost += 128 * (max(0, size - 8) // 3)
        offset += size
    raise RigError('TEXTURE_DECODE', 'Missing JPEG scan.')


def metadata_cost(data):
    """Check source depth and budget retained metadata before Image.open."""
    if data.startswith(b'\xff\xd8'):
        return jpeg_metadata_cost(data)
    if data.startswith(b'RIFF') and data[8:12] == b'WEBP':
        # Pillow assembles the encoded stream and copies ICC, EXIF and XMP.
        return 2 * len(data)
    require(data.startswith(b'\x89PNG\r\n\x1a\n'), 'TEXTURE_FORMAT',
            'Inputs must be PNG, JPEG or WebP.')
    require(len(data) >= 33 and data[8:16] == b'\x00\x00\x00\x0dIHDR',
            'TEXTURE_DECODE', 'Invalid PNG header.')
    require(data[24] == 8, 'TEXTURE_FORMAT', 'PNG inputs require 8-bit samples.')
    from PIL import ImageFile

    cost = 0
    seen_idat = False
    join_buffer = 0
    offset = 8
    while offset < len(data):
        require(offset + 12 <= len(data), 'TEXTURE_DECODE', 'Invalid PNG chunk.')
        size = int.from_bytes(data[offset:offset + 4], 'big')
        end = offset + 12 + size
        require(end <= len(data), 'TEXTURE_DECODE', 'Invalid PNG chunk length.')
        kind = data[offset + 4:offset + 8]
        if kind == b'IEND':
            break
        if kind == b'IDAT':
            seen_idat = True
        if seen_idat:
            # Pillow verify() keeps each four-byte ID from the first IDAT
            # until IEND. Include bytes object overhead and list capacity.
            cost += 64
        if size > ImageFile.SAFEBLOCK:
            # _safe_read joins blocks while they are still live. Only one
            # chunk is joined at a time, even during nested image opens.
            join_buffer = max(join_buffer, size)
        require(kind not in (b'zTXt', b'iCCP'), 'TEXTURE_LIMIT',
                'Compressed PNG metadata is not permitted within the working budget.')
        if kind == b'iTXt':
            start = offset + 8
            separator = data.find(b'\0', start, start + size)
            require(separator >= start and separator + 1 < start + size,
                    'TEXTURE_DECODE', 'Invalid PNG international text chunk.')
            require(data[separator + 1] == 0, 'TEXTURE_LIMIT',
                    'Compressed PNG metadata is not permitted within the working budget.')
        if kind in (b'tEXt', b'iTXt'):
            # Allow for chunk reads and splits, decoded strings and Pillow's
            # string subclass (up to four bytes per character), plus objects.
            cost += 16 * size + 1024
        elif kind == b'eXIf':
            # The outer decoder retains prefixed EXIF while the verifier
            # reads the chunk and constructs its own prefixed copy.
            cost += 3 * size + 256
        elif kind[1:2].islower():
            # Pillow stores private chunks as (kind, payload[, after_idat]).
            cost += 256 + size
        offset = end
    return cost + join_buffer


def input_dimensions(data, role):
    from PIL import Image

    if data.startswith(b'RIFF') and data[8:12] == b'WEBP':
        # WebP opens allocate the canvas immediately. Use the pinned Pillow
        # header reader and defer opening to decode_texture after admission.
        # WebP always supplies RGB or RGBA.
        from PIL import WebPImagePlugin
        get_size = getattr(WebPImagePlugin, '_get_size', None)
        require(get_size is not None, 'TEXTURE_FORMAT', 'WebP requires Pillow header inspection.')
        size = get_size(data[:30])
        require(size is not None and int.from_bytes(data[4:8], 'little') + 8 == len(data),
                'TEXTURE_DECODE', 'Invalid WebP header.')
        return size

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as image:
                if role == 'normal':
                    require(image.mode in ('RGB', 'RGBA'), 'TEXTURE_FORMAT',
                            'Normal conversion requires an RGB or RGBA input.')
                else:
                    require(image.mode != 'CMYK', 'TEXTURE_FORMAT',
                            'ORM packing cannot copy red samples from CMYK inputs.')
                return image.size
    except RigError:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise RigError('TEXTURE_LIMIT', 'Input exceeds resolution or pixel limit.') from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise RigError('TEXTURE_DECODE', 'Texture cannot be decoded safely: ' + str(exc)) from exc


def read_inputs(paths, limits, max_resolution, target=None, return_sizes=False):
    """Admit the aggregate working set before decoding any raster."""
    selected = [(role, path) for role, path in paths.items() if path is not None]
    require(selected, 'TEXTURE_PACK', 'At least one input map is required to determine dimensions.')
    payloads = {}
    dimensions = None
    source_sizes = {}
    total = 0
    metadata_bytes = 0
    count = len(selected)
    # Reserve output storage up front for explicit-size packs. Source decode
    # costs are added from each header independently below because resized
    # inputs can have different dimensions.
    pixel_cost = ((target[0] * target[1] * (96 * count + 128)) if target else 0)
    for role, path in selected:
        remaining_encoded = limits.encoded_bytes - total
        require(remaining_encoded > 0, 'TEXTURE_LIMIT', 'Aggregate encoded inputs exceed byte limit.')
        remaining_working = (limits.working_bytes - pixel_cost - metadata_bytes - 2 * total) // 2
        require(remaining_working > 0, 'TEXTURE_LIMIT', 'Aggregate working-set budget exceeded.')
        read_limit = min(remaining_encoded, remaining_working)
        with open(path, 'rb') as stream:
            data = stream.read(read_limit + 1)
        require(len(data) > 0, 'TEXTURE_LIMIT', 'Input cannot be empty.')
        require(len(data) <= limits.encoded_bytes, 'TEXTURE_LIMIT', 'Input exceeds encoded byte limit.')
        total += len(data)
        require(total <= limits.encoded_bytes, 'TEXTURE_LIMIT', 'Aggregate encoded inputs exceed byte limit.')
        require(len(data) <= remaining_working, 'TEXTURE_LIMIT', 'Aggregate working-set budget exceeded.')
        metadata_bytes += metadata_cost(data)
        require(pixel_cost + metadata_bytes + 2 * total <= limits.working_bytes,
                'TEXTURE_LIMIT', 'Aggregate working-set budget exceeded.')
        width, height = input_dimensions(data, role)
        require(0 < width <= max_resolution and 0 < height <= max_resolution and width * height <= limits.pixels,
                'TEXTURE_LIMIT', 'Input exceeds resolution or pixel limit.')
        source_sizes[role] = (width, height)
        if dimensions is None:
            dimensions = (width, height)
            target_width, target_height = target or dimensions
            require(target_width <= max_resolution and target_height <= max_resolution
                    and target_width * target_height <= limits.pixels,
                    'TEXTURE_LIMIT', 'Target exceeds resolution or pixel limit.')
        # Account this source's decoded raster and resampling temporary from
        # its own header. For implicit output dimensions, matching inputs share
        # the prior aggregate estimate; explicit targets can mix source sizes.
        if target is None:
            if dimensions == (width, height) and len(source_sizes) == 1:
                pixel_cost = width * height * (160 * count + 128)
        else:
            pixel_cost += width * height * 256
        if len(source_sizes) == 1 or target is not None:
            require(pixel_cost + metadata_bytes + 2 * total <= limits.working_bytes,
                    'TEXTURE_LIMIT', 'Aggregate working-set budget exceeded.')
        elif target is None:
            require((width, height) == dimensions, 'TEXTURE_PACK', 'Input maps must have matching dimensions.')
        payloads[role] = data
    width, height = target or dimensions
    return (payloads, width, height, source_sizes) if return_sizes else (payloads, width, height)


def resample_data(pixels, width, height):
    """Center-aligned bilinear interpolation of normalized data values."""
    import numpy as np
    source_height, source_width = pixels.shape[:2]
    x = (np.arange(width, dtype=np.float64) + 0.5) * source_width / width - 0.5
    y = (np.arange(height, dtype=np.float64) + 0.5) * source_height / height - 0.5
    x = np.clip(x, 0, source_width - 1); y = np.clip(y, 0, source_height - 1)
    x0 = np.floor(x).astype(np.intp); y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, source_width - 1); y1 = np.minimum(y0 + 1, source_height - 1)
    fx = (x - x0)[None, :, None]; fy = (y - y0)[:, None, None]
    top = pixels[y0[:, None], x0[None, :]] * (1 - fx) + pixels[y0[:, None], x1[None, :]] * fx
    bottom = pixels[y1[:, None], x0[None, :]] * (1 - fx) + pixels[y1[:, None], x1[None, :]] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


def execute(args):
    import numpy as np
    limits = Limits(encoded_bytes=args.max_encoded_bytes, pixels=args.max_pixels,
                    working_bytes=args.max_working_bytes, output_bytes=args.max_output_bytes)
    require(0 < args.max_resolution <= 16384, 'TEXTURE_LIMIT', 'Maximum resolution must be in 1..16384.')
    require(Path(args.output).suffix.lower() == '.png', 'TEXTURE_FORMAT', 'Output must be a PNG file.')
    paths = ({name: getattr(args, name) for name in ('occlusion', 'roughness', 'metallic')}
             if args.command == 'pack-orm' else {'normal': args.input})
    target = None
    if args.command == 'pack-orm':
        target_width, target_height = getattr(args, 'width', None), getattr(args, 'height', None)
        require((target_width is None) == (target_height is None), 'TEXTURE_PACK',
                'Specify both target width and height.')
        if target_width is not None:
            require(type(target_width) is int and type(target_height) is int
                    and 0 < target_width <= 16384 and 0 < target_height <= 16384
                    and target_width & (target_width - 1) == 0
                    and target_height & (target_height - 1) == 0,
                    'TEXTURE_DIMENSIONS', 'Target dimensions must be powers of two in 1..16384.')
            target = (target_width, target_height)
    payloads, width, height, source_sizes = read_inputs(paths, limits, args.max_resolution, target, True)
    decoded = {role: decode_texture(data, role=role, encoding='data',
                                    limits=replace(limits, encoded_bytes=len(data)))
               for role, data in payloads.items()}
    sources = {role: {'sha256': digest(data)} for role, data in payloads.items()}
    if args.command == 'pack-orm':
        textures = []
        for role, default in (('occlusion', 1.0), ('roughness', 1.0), ('metallic', 0.0)):
            if role in decoded:
                require(decoded[role].bit_depth == 8, 'TEXTURE_FORMAT',
                        'ORM packing requires 8-bit inputs to preserve samples.')
                texture = decoded[role]
                if (texture.width, texture.height) != (width, height):
                    texture.pixels = resample_data(texture.pixels, width, height)
                textures.append(texture)
            else:
                pixels = np.broadcast_to(np.array([default] * 4, dtype=np.float32), (height, width, 4))
                textures.append(DecodedTexture(pixels, 'default', '', role, 'data'))
                sources[role] = {'default': default}
        output = pack_channels(textures, limits=limits)
        receipt = {'operation': 'pack-orm', 'sources': sources}
        if any(size != (width, height) for size in source_sizes.values()):
            for role, size in source_sizes.items():
                receipt['sources'][role]['size'] = list(size)
            receipt.update(target_size=[width, height], filter='bilinear-data')
    else:
        texture = decoded['normal']
        require(texture.bit_depth == 8, 'TEXTURE_FORMAT', 'Normal conversion requires 8-bit input to preserve samples.')
        require(texture.channels >= 3, 'TEXTURE_FORMAT', 'Normal conversion requires at least RGB channels.')
        pixels = texture.pixels.copy()
        pixels[:, :, 1] = 1.0 - pixels[:, :, 1]
        output = encode_png(pixels, encoding='data', limits=limits)
        receipt = {'operation': 'convert-normal', 'direction': args.direction,
                   'orientation': ('opengl-positive-y' if args.direction == 'directx-to-opengl' else 'directx-negative-y'),
                   'sources': sources}
    # Exclusive creation also rejects an output that aliases an existing input.
    stream = open(args.output, 'xb')
    try:
        with stream:
            stream.write(output)
    except BaseException as exc:
        try:
            if not stream.closed:
                stream.close()
        except OSError:
            pass
        try:
            Path(args.output).unlink(missing_ok=True)
        except OSError as cleanup_error:
            if hasattr(exc, 'add_note'):
                exc.add_note(f'Output cleanup also failed: {cleanup_error}')
        raise
    receipt.update(width=width, height=height, encoding='data', sha256=digest(output))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pack = sub.add_parser('pack-orm', help='Pack 8-bit red channels into ORM; missing maps use white, white, black.')
    for role in ('occlusion', 'roughness', 'metallic'):
        pack.add_argument('--' + role)
    pack.add_argument('--width', type=int, help='Power-of-two output width for ORM resizing.')
    pack.add_argument('--height', type=int, help='Power-of-two output height for ORM resizing.')
    normal = sub.add_parser('convert-normal', help='Flip the green channel of an 8-bit RGB or RGBA normal map.')
    normal.add_argument('--input', required=True)
    normal.add_argument('--direction', required=True, choices=('directx-to-opengl', 'opengl-to-directx'))
    for command in (pack, normal):
        command.add_argument('--output', required=True)
        command.add_argument('--max-resolution', type=int, default=16384)
        command.add_argument('--max-pixels', type=int, default=Limits.pixels)
        command.add_argument('--max-encoded-bytes', type=int, default=Limits.encoded_bytes)
        command.add_argument('--max-working-bytes', type=int, default=Limits.working_bytes)
        command.add_argument('--max-output-bytes', type=int, default=Limits.output_bytes)
    args = parser.parse_args()
    try:
        print(json.dumps(execute(args), sort_keys=True))
    except (RigError, OSError, ValueError, Warning) as exc:
        report = exc.report if isinstance(exc, RigError) else {'code': 'TEXTURE_IO', 'message': str(exc)}
        print(json.dumps({'error': report}), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
