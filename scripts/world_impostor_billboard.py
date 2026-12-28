"""Build a canonical +Z-facing card from aligned, supplied turntable atlases.

Each pass supplies a static PNG ``path`` and a ``cells`` mapping of direction to
(column, row), measured from the atlas's top left. All three mappings must
match. Pixel-edge anchors come from bridge_2d3d_turntable; the card origin is
the projected world origin, in meters. This does not render or encode passes.
"""
from dataclasses import dataclass
import hashlib
import io
import math
import os
import stat
from pathlib import Path

import numpy as np
from PIL import Image

from rig_contracts import DEFAULT_LIMITS
from rig_gltf import export_geometry, read_gltf
from rig_import import _decode_texture
from rig_models import Geometry, Mesh, TextureImage, validate_geometry

DIRECTIONS = ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')
ROLES = ('color', 'normal', 'depth')
ANCHOR_TOLERANCE_PX = 1e-7
ATLAS_BYTE_LIMIT = 64 * 1024 * 1024


@dataclass
class ImpostorCard:
    geometry: Geometry
    metadata: dict


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def build_card(passes, framing, *, direction='N'):
    """Validate aligned atlas layouts and return native geometry and cell metadata.

    The three role descriptors are {'path': PNG path, 'cells': {direction:
    (column, row)}}. Cells must be unique and fit all equally sized atlases.
    Identical layout metadata establishes declared alignment, not image content
    registration or normal/depth encoding correctness.
    """
    if direction not in DIRECTIONS or not isinstance(passes, dict) or set(passes) != set(ROLES):
        raise ValueError('expected a selected direction and color, normal, depth passes')
    try:
        width, height = framing['cell_size']
        scale = framing['pixels_per_unit']
        views = framing['views']
        ortho = framing['ortho_height']
        if any(type(n) is not int or not 1 <= n <= 16384 for n in (width, height)):
            raise ValueError('invalid cell dimensions')
        if not _number(scale) or scale <= 0 or not _number(ortho) or not math.isclose(ortho * scale, height, rel_tol=1e-9):
            raise ValueError('invalid framing scale')
        if len(views) != 8 or {v['direction'] for v in views} != set(DIRECTIONS):
            raise ValueError('framing must cover eight directions')
        anchors = []
        for view in views:
            anchor = view['anchor_px']
            matrix = view['world_to_camera']
            if (len(anchor) != 2 or not all(_number(v) for v in anchor)
                    or not -ANCHOR_TOLERANCE_PX <= anchor[0] <= width + ANCHOR_TOLERANCE_PX
                    or not -ANCHOR_TOLERANCE_PX <= anchor[1] <= height + ANCHOR_TOLERANCE_PX
                    or len(matrix) != 4 or any(len(row) != 4 or not all(_number(v) for v in row) for row in matrix)
                    or tuple(matrix[3]) != (0, 0, 0, 1)
                    or not math.isclose(anchor[0], width/2 + matrix[0][3]*scale, abs_tol=1e-7)
                    or not math.isclose(anchor[1], height/2 - matrix[1][3]*scale, abs_tol=1e-7)):
                raise ValueError('invalid projected origin')
            anchors.append((min(width, max(0, anchor[0])), min(height, max(0, anchor[1]))))
        if any(not all(math.isclose(a, b, abs_tol=1e-7) for a, b in zip(anchors[0], anchor)) for anchor in anchors[1:]):
            raise ValueError('view anchors are not aligned')
        data, sizes, layouts = {}, {}, {}
        for role in ROLES:
            descriptor = passes[role]
            cells = descriptor['cells']
            if set(cells) != set(DIRECTIONS):
                raise ValueError('each pass must cover eight directions')
            layout = {}
            for name in DIRECTIONS:
                cell = cells[name]
                if len(cell) != 2 or any(type(n) is not int or n < 0 for n in cell):
                    raise ValueError('invalid cell location')
                layout[name] = tuple(cell)
            if len(set(layout.values())) != 8:
                raise ValueError('cells must be unique')
            path = Path(descriptor['path'])
            fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0))
            with os.fdopen(fd, 'rb') as source:
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    raise ValueError('atlas must be a regular file')
                raw = source.read(ATLAS_BYTE_LIMIT + 1)
            if len(raw) > ATLAS_BYTE_LIMIT:
                raise ValueError('atlas exceeds byte limit')
            mime, _ = _decode_texture(raw, DEFAULT_LIMITS)
            if mime != 'image/png':
                raise ValueError('atlas must be a PNG')
            with Image.open(io.BytesIO(raw)) as image:
                sizes[role] = image.size
            data[role] = raw
            layouts[role] = layout
        aw, ah = sizes['color']
        if any(size != (aw, ah) for size in sizes.values()) or aw % width or ah % height:
            raise ValueError('atlas dimensions do not align with cells')
        if any(layout != layouts['color'] for layout in layouts.values()):
            raise ValueError('pass layouts do not align')
        if any((col+1)*width > aw or (row+1)*height > ah for col, row in layouts['color'].values()):
            raise ValueError('cell outside atlas')
    except (KeyError, TypeError, IndexError, OSError, OverflowError) as error:
        raise ValueError('invalid framing or atlas descriptor') from error

    ax, ay = anchors[0]
    left, right = -ax/scale, (width-ax)/scale
    bottom, top = (ay-height)/scale, ay/scale
    records = {}
    for name in DIRECTIONS:
        col, row = layouts['color'][name]
        rect = [col*width, row*height, (col+1)*width, (row+1)*height]
        records[name] = {'cell': [col, row], 'pixel_rect': rect,
                         'uv_rect': [rect[0]/aw, rect[1]/ah, rect[2]/aw, rect[3]/ah]}
    u0, v0, u1, v1 = records[direction]['uv_rect']
    mesh = Mesh('impostor', np.array([[left, bottom, 0], [right, bottom, 0], [right, top, 0], [left, top, 0]], dtype=np.float64),
                np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32), material=0,
                attributes={'NORMAL': np.tile([0., 0., 1.], (4, 1)),
                            'TEXCOORD_0': np.array([[u0, v1], [u1, v1], [u1, v0], [u0, v0]], dtype=np.float64)})
    geometry = Geometry([mesh])
    geometry.images.append(TextureImage('color', 'image/png', data['color']))
    geometry.samplers.append({'minFilter': 9728, 'magFilter': 9728})
    geometry.textures.append({'source': 0, 'sampler': 0})
    geometry.materials.append({'alphaMode': 'BLEND', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0, 'roughnessFactor': 1}})
    validate_geometry(geometry)
    return ImpostorCard(geometry, {'direction': direction, 'cell_size': [width, height],
        'atlas_size': [aw, ah], 'pixels_per_unit': scale, 'anchor_px': list(anchors[0]),
        'directions': records, 'pass_sha256': {role: hashlib.sha256(data[role]).hexdigest() for role in ROLES}})


def _check_spans(positions, expected):
    spans = np.ptp(np.asarray(positions, dtype=np.float64)[:, :2], axis=0)
    if (not np.all(np.isfinite(spans)) or np.any(spans <= 0)
            or not np.allclose(spans, expected, rtol=1e-6, atol=0)):
        raise ValueError('card spans did not survive float32 conversion')


def export_card(card, destination):
    """Export via the native GLB writer and reopen to verify geometry and UVs."""
    path = Path(destination)
    if path.suffix.lower() != '.glb':
        raise ValueError('destination must be a GLB')
    mesh = card.geometry.meshes[0]
    spans = np.ptp(np.asarray(mesh.positions, dtype=np.float64)[:, :2], axis=0)
    with np.errstate(over='ignore', invalid='ignore'):
        float_positions = np.asarray(mesh.positions, dtype=np.float32)
    _check_spans(float_positions, spans)
    receipt = export_geometry(card.geometry, path)
    doc = read_gltf(path)
    primitive = doc.json['meshes'][0]['primitives'][0]
    positions = doc.accessor(primitive['attributes']['POSITION'])
    normals = doc.accessor(primitive['attributes']['NORMAL'])
    uv = doc.accessor(primitive['attributes']['TEXCOORD_0'])
    indices = doc.accessor(primitive['indices']).reshape(-1, 3)
    _check_spans(positions, spans)
    if (indices.shape != (2, 3) or not np.array_equal(indices, mesh.triangles)
            or not np.allclose(positions, mesh.positions, rtol=1e-6, atol=1e-7)
            or not np.array_equal(normals, mesh.attributes['NORMAL'])
            or not np.allclose(uv, mesh.attributes['TEXCOORD_0'], rtol=1e-6, atol=1e-7)
            or np.any(uv < 0) or np.any(uv > 1)):
        raise ValueError('exported card did not round trip')
    return receipt
