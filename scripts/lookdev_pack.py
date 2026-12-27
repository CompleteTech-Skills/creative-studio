"""Pack data textures or flip normal-map green into a new PNG.

Prints a JSON receipt with input and output hashes to standard output. Scalar
inputs use their red channel; at least one input supplies the output dimensions.
"""
import argparse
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


def read_inputs(paths, limits, max_resolution):
    """Admit the aggregate working set before decoding any raster."""
    from PIL import Image
    payloads = {}
    sizes = {}
    total = 0
    for role, path in paths.items():
        if path is None:
            continue
        with open(path, 'rb') as stream:
            data = stream.read(limits.encoded_bytes + 1)
        require(0 < len(data) <= limits.encoded_bytes, 'TEXTURE_LIMIT', 'Input exceeds encoded byte limit.')
        total += len(data)
        require(total <= limits.encoded_bytes, 'TEXTURE_LIMIT', 'Aggregate encoded inputs exceed byte limit.')
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
        require(0 < width <= max_resolution and 0 < height <= max_resolution and width * height <= limits.pixels,
                'TEXTURE_LIMIT', 'Input exceeds resolution or pixel limit.')
        payloads[role] = data
        sizes[role] = (width, height)
    require(payloads, 'TEXTURE_PACK', 'At least one input map is required to determine dimensions.')
    require(len(set(sizes.values())) == 1, 'TEXTURE_PACK', 'Input maps must have matching dimensions.')
    width, height = next(iter(sizes.values()))
    # Covers resident decoded arrays, the most expensive shared decoder, and
    # packing/encoding temporaries, plus encoded inputs and output buffers.
    estimate = width * height * (160 * len(payloads) + 128) + 2 * total
    require(estimate <= limits.working_bytes, 'TEXTURE_LIMIT', 'Aggregate working-set budget exceeded.')
    return payloads, width, height


def execute(args):
    import numpy as np
    limits = Limits(encoded_bytes=args.max_encoded_bytes, pixels=args.max_pixels,
                    working_bytes=args.max_working_bytes, output_bytes=args.max_output_bytes)
    require(0 < args.max_resolution <= 16384, 'TEXTURE_LIMIT', 'Maximum resolution must be in 1..16384.')
    require(Path(args.output).suffix.lower() == '.png', 'TEXTURE_FORMAT', 'Output must be a PNG file.')
    paths = ({name: getattr(args, name) for name in ('occlusion', 'roughness', 'metallic')}
             if args.command == 'pack-orm' else {'normal': args.input})
    payloads, width, height = read_inputs(paths, limits, args.max_resolution)
    decoded = {role: decode_texture(data, role=role, encoding='data', limits=limits)
               for role, data in payloads.items()}
    sources = {role: {'sha256': digest(data)} for role, data in payloads.items()}
    if args.command == 'pack-orm':
        textures = []
        for role, default in (('occlusion', 1.0), ('roughness', 1.0), ('metallic', 0.0)):
            if role in decoded:
                textures.append(decoded[role])
            else:
                pixels = np.broadcast_to(np.array([default] * 4, dtype=np.float32), (height, width, 4))
                textures.append(DecodedTexture(pixels, 'default', '', role, 'data'))
                sources[role] = {'default': default}
        output = pack_channels(textures, limits=limits)
        receipt = {'operation': 'pack-orm', 'sources': sources}
    else:
        texture = decoded['normal']
        require(texture.bit_depth == 8, 'TEXTURE_FORMAT', 'Normal conversion requires 8-bit input to preserve samples.')
        pixels = texture.pixels.copy()
        pixels[:, :, 1] = 1.0 - pixels[:, :, 1]
        output = encode_png(pixels, encoding='data', limits=limits)
        receipt = {'operation': 'convert-normal', 'direction': args.direction,
                   'orientation': ('opengl-positive-y' if args.direction == 'directx-to-opengl' else 'directx-negative-y'),
                   'sources': sources}
    # Exclusive creation also rejects an output that aliases an existing input.
    with open(args.output, 'xb') as stream:
        try:
            stream.write(output)
        except BaseException:
            stream.close()
            Path(args.output).unlink(missing_ok=True)
            raise
    receipt.update(width=width, height=height, encoding='data', sha256=digest(output))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    pack = sub.add_parser('pack-orm', help='Pack red channels into ORM; missing maps use white, white, black.')
    for role in ('occlusion', 'roughness', 'metallic'):
        pack.add_argument('--' + role)
    normal = sub.add_parser('convert-normal', help='Flip the green channel of an 8-bit normal map.')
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
