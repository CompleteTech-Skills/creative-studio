"""Pack whole base-color PNGs into a shared glTF atlas without baking.

Rectangles are (left, top, width, height) in pixels, in mesh order. The
padding surrounds each rectangle, including at atlas edges.
glTF UVs and PNG rows both use the upper-left origin. UVs address the whole
source image, so partial UV bounds do not crop or stretch the source texture.
"""
from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from atomic_publish import _rename_no_replace
from rig_models import Geometry, TextureImage, validate_geometry
from model3d_interchange import export_mesh
from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_import import _decode_texture
from uv_diagnostics import inspect_uvs


def _map_uvs(uv, origin, extent, size, nearest):
    mapped = (uv * extent + origin) / size
    # Clamp to the tile, or to the translated source texel when the
    # sampler can use nearest filtering at the base level.
    start = np.asarray(origin)
    end = start + extent
    if nearest:
        source_pixels = np.multiply(uv, extent, dtype=np.float32)
        start = start + np.minimum(source_pixels.astype(np.int64), np.asarray(extent) - 1)
        end = start + 1

    # Keep both double and float32 pixel products in [start, end).
    # Even a UV just below end / size can multiply back to end.
    lo = (start / size).astype(np.float32)
    lo = np.where(lo * np.asarray(size, dtype=np.float64) < start,
                  np.nextafter(lo, np.float32(np.inf)), lo)
    hi = (end / size).astype(np.float32)
    scale = np.asarray(size, dtype=np.float32)
    outside = hi * scale >= end
    while np.any(outside):
        np.nextafter(hi, np.float32(-np.inf), out=hi, where=outside)
        outside = hi * scale >= end
    if np.any(lo > hi):
        raise ValueError('Atlas UV cannot be represented in float32')
    return np.clip(mapped.astype(np.float32), lo, hi)


def pack_atlas(source: Geometry, size: tuple[int, int], padding_px: int = 0):
    """Return a new Geometry and its content rectangles; never mutate source.

    All materials must have identical non-texture properties and a base-color
    PNG on TEXCOORD_0. Only clamp-to-edge samplers are supported; texture
    transforms, other channels, extensions and differing samplers are rejected.
    Both filters must explicitly select nearest or linear. Linear filtering
    needs at least one pixel of padding to hold copies of the edge texels.
    Images retain their original resolution. Shelf packing follows mesh order.
    """
    if (len(size) != 2 or any(type(n) is not int or n <= 0 for n in size)
            or type(padding_px) is not int or padding_px < 0):
        raise ValueError('Atlas size and padding must be nonnegative integer pixels')
    validate_geometry(source)
    width, height = size
    atlas_pixels = width * height
    require(atlas_pixels <= 16_777_216 and atlas_pixels * 16 <= DEFAULT_LIMITS['memory_bytes'] // 2,
            'RIG_LIMIT_TEXTURE', 'Atlas exceeds the pixel/memory budget.')
    images, samplers, canonical = [], [], None
    for mesh in source.meshes:
        material = deepcopy(source.materials[mesh.material])
        if set(material) - {'name', 'pbrMetallicRoughness', 'alphaMode', 'alphaCutoff', 'doubleSided', 'emissiveFactor'}:
            raise ValueError('Unsupported material properties or texture channels')
        material.pop('name', None)
        pbr = material.get('pbrMetallicRoughness', {})
        if set(pbr) - {'baseColorTexture', 'baseColorFactor', 'metallicFactor', 'roughnessFactor'}:
            raise ValueError('Unsupported material PBR channels')
        binding = pbr.pop('baseColorTexture', None)
        if not isinstance(binding, dict) or set(binding) - {'index', 'texCoord'} or binding.get('texCoord', 0) != 0:
            raise ValueError('Unsupported material base-color binding')
        if canonical is None:
            canonical = material
        elif material != canonical:
            raise ValueError('Incompatible material properties')
        texture = source.textures[binding['index']]
        if set(texture) - {'name', 'source', 'sampler'}:
            raise ValueError('Unsupported material texture properties')
        sampler = deepcopy(source.samplers[texture['sampler']]) if 'sampler' in texture else {}
        sampler.pop('name', None)
        samplers.append(sampler)
        img = source.images[texture['source']]
        if img.mime_type != 'image/png':
            raise ValueError('Base-color material image must be PNG')
        with Image.open(BytesIO(img.data)) as picture:
            if picture.format != 'PNG':
                raise ValueError('Base-color material image must be PNG')
            # IHDR stores bit depth before color type. Pillow can expose
            # 16-bit truecolor as RGB or RGBA even before conversion.
            if img.data[24] == 16:
                raise ValueError('16-bit PNG is not supported')
            dimensions = picture.size
        pixels = dimensions[0] * dimensions[1]
        require(0 < pixels <= 16_777_216 and (atlas_pixels + pixels) * 16 <= DEFAULT_LIMITS['memory_bytes'] // 2,
                'RIG_LIMIT_TEXTURE', 'Atlas and texture exceed the pixel/memory budget.')
        images.append((img, dimensions))
        report = inspect_uvs(mesh, dimensions)
        uv = np.asarray(mesh.attributes.get('TEXCOORD_0'))
        if report['status'] != 'ok' or report['out_of_range_ratio'] or np.any((uv < 0) | (uv > 1)):
            raise ValueError('UV coordinates must be present and within [0, 1]')
    if any(s != samplers[0] for s in samplers[1:]):
        raise ValueError('Conflicting texture samplers')
    sampler = samplers[0]
    if (set(sampler) - {'magFilter', 'minFilter', 'wrapS', 'wrapT'}
            or sampler.get('wrapS', 10497) != 33071 or sampler.get('wrapT', 10497) != 33071):
        raise ValueError('Unsupported sampler: clamp-to-edge is required')

    filters = (sampler.get('magFilter'), sampler.get('minFilter'))
    if any(value not in (9728, 9729) for value in filters):
        raise ValueError('Sampler filters must explicitly select nearest or linear without mipmaps')
    nearest = 9728 in filters
    linear = 9729 in filters
    if linear and padding_px == 0:
        raise ValueError('Linear filtering requires at least one pixel of padding')

    rects = []
    x = y = shelf = 0
    for _, (w, h) in images:
        outer_w, outer_h = w + 2*padding_px, h + 2*padding_px
        if x + outer_w > width:
            x, y, shelf = 0, y + shelf, 0
        if x + outer_w > width or y + outer_h > height:
            raise ValueError('Images do not fit in atlas')
        rects.append((x + padding_px, y + padding_px, w, h))
        x += outer_w
        shelf = max(shelf, outer_h)

    atlas = Image.new('RGBA', size, (0, 0, 0, 0))
    meshes = []
    for original, (img, _), (x, y, w, h) in zip(source.meshes, images, rects):
        _decode_texture(img.data, DEFAULT_LIMITS, atlas_pixels)
        with Image.open(BytesIO(img.data)) as picture:
            # Pillow expands 2- and 4-bit grayscale samples to 8 bits
            # but leaves the tRNS key in the original sample range.
            depth, color_type = img.data[24:26]
            if color_type == 0 and depth in (2, 4) and 'transparency' in picture.info:
                picture.info['transparency'] *= 255 // ((1 << depth) - 1)
            with picture.convert('RGBA') as tile:
                if linear:
                    # A bilinear footprint at a corner crosses both tile edges.
                    border = ((padding_px, padding_px), (padding_px, padding_px), (0, 0))
                    with Image.fromarray(np.pad(np.asarray(tile), border, mode='edge')) as padded:
                        atlas.paste(padded, (x - padding_px, y - padding_px))
                else:
                    atlas.paste(tile, (x, y))
        mesh = deepcopy(original)
        uv = np.asarray(original.attributes['TEXCOORD_0'], dtype=np.float64)
        mesh.attributes['TEXCOORD_0'] = _map_uvs(uv, (x, y), (w, h), size, nearest)
        mesh.material = 0
        meshes.append(mesh)
    data = BytesIO()
    atlas.save(data, format='PNG')
    canonical.setdefault('pbrMetallicRoughness', {})['baseColorTexture'] = {'index': 0}
    result = Geometry(meshes, [canonical], [TextureImage('atlas', 'image/png', data.getvalue())],
                      [{'source': 0, 'sampler': 0}], [sampler])
    return result, rects


def export_atlas(source: Geometry, size: tuple[int, int], padding_px: int, destination: str | Path):
    """Publish model.glb and its atlas.png together in a new directory."""
    destination = Path(destination).absolute()
    parent = destination.parent.resolve(strict=True)
    destination = parent / destination.name
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)

    geometry, rects = pack_atlas(source, size, padding_px)
    # Interchange validates the encoded mesh by reimporting before publication.
    with tempfile.TemporaryDirectory(prefix='.atlas-', dir=parent) as temporary:
        staged = Path(temporary) / 'verified'
        export_mesh(geometry, staged, format='glb')
        # The interchange manifest covers only the GLB, not this pair.
        (staged / 'manifest.json').unlink()
        (staged / 'atlas.png').write_bytes(geometry.images[0].data)
        _rename_no_replace(staged, destination)
    return rects
