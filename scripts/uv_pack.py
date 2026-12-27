"""Pack whole base-color PNGs into a shared glTF atlas without baking.

Rectangles are (left, top, width, height) in pixels, in mesh order. The
padding is a transparent border on *each* rectangle, including atlas edges.
glTF UVs and PNG rows both use the upper-left origin. UVs address the whole
source image, so partial UV bounds do not crop or stretch the source texture.
"""
from __future__ import annotations

from copy import deepcopy
from io import BytesIO

import numpy as np
from PIL import Image

from rig_models import Geometry, TextureImage, validate_geometry
from rig_gltf import export_geometry
from uv_diagnostics import inspect_uvs


def pack_atlas(source: Geometry, size: tuple[int, int], padding_px: int = 0):
    """Return a new Geometry and its content rectangles; never mutate source.

    All materials must have identical non-texture properties and a base-color
    PNG on TEXCOORD_0. Only clamp-to-edge samplers are supported; texture
    transforms, other channels, extensions and differing samplers are rejected.
    Images retain their original resolution. Shelf packing follows mesh order.
    """
    if (len(size) != 2 or any(type(n) is not int or n <= 0 for n in size)
            or type(padding_px) is not int or padding_px < 0):
        raise ValueError('Atlas size and padding must be nonnegative integer pixels')
    validate_geometry(source)
    width, height = size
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
            images.append(picture.convert('RGBA'))
        report = inspect_uvs(mesh, images[-1].size)
        uv = np.asarray(mesh.attributes.get('TEXCOORD_0'))
        if report['status'] != 'ok' or report['out_of_range_ratio'] or np.any((uv < 0) | (uv > 1)):
            raise ValueError('UV coordinates must be present and within [0, 1]')
    if any(s != samplers[0] for s in samplers[1:]):
        raise ValueError('Conflicting texture samplers')
    sampler = samplers[0]
    if (set(sampler) - {'magFilter', 'minFilter', 'wrapS', 'wrapT'}
            or sampler.get('wrapS', 10497) != 33071 or sampler.get('wrapT', 10497) != 33071):
        raise ValueError('Unsupported sampler: clamp-to-edge is required')

    rects = []
    x = y = shelf = 0
    for picture in images:
        w, h = picture.size
        outer_w, outer_h = w + 2*padding_px, h + 2*padding_px
        if x + outer_w > width:
            x, y, shelf = 0, y + shelf, 0
        if x + outer_w > width or y + outer_h > height:
            raise ValueError('Images do not fit in atlas')
        rects.append((x + padding_px, y + padding_px, w, h))
        x += outer_w
        shelf = max(shelf, outer_h)

    atlas = Image.new('RGBA', size, (0, 0, 0, 0))
    meshes = deepcopy(source.meshes)
    for mesh, picture, (x, y, w, h) in zip(meshes, images, rects):
        atlas.paste(picture, (x, y))
        uv = np.asarray(mesh.attributes['TEXCOORD_0'], dtype=np.float64)
        mesh.attributes['TEXCOORD_0'] = (uv * [w, h] + [x, y]) / [width, height]
        mesh.material = 0
    data = BytesIO()
    atlas.save(data, format='PNG')
    canonical.setdefault('pbrMetallicRoughness', {})['baseColorTexture'] = {'index': 0}
    result = Geometry(meshes, [canonical], [TextureImage('atlas', 'image/png', data.getvalue())],
                      [{'source': 0, 'sampler': 0}], [sampler])
    return result, rects


def export_atlas(source: Geometry, size: tuple[int, int], padding_px: int, glb_path, png_path):
    """Write a shared-texture GLB and the identical standalone atlas PNG."""
    geometry, rects = pack_atlas(source, size, padding_px)
    export_geometry(geometry, glb_path)
    from pathlib import Path
    Path(png_path).write_bytes(geometry.images[0].data)
    return rects
