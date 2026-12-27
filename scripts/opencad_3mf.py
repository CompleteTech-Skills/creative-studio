"""Deterministic, bounded 3MF Core output for static solid-colored geometry.

Positions are canonical Y-up meters. Colors are glTF linear RGB converted to
8-bit sRGB; 3MF base materials cannot retain glTF PBR shading. This writer
produces bytes only and does not admit files or implement a 3MF reader.
"""
from __future__ import annotations

import io
import math
import zipfile
from xml.sax.saxutils import quoteattr

from model3d_contracts import LIMITS
from model3d_coordinates import conversion_matrix, transform_geometry
from rig_errors import require
from rig_models import Geometry, validate_geometry

_MODEL = 'http://schemas.microsoft.com/3dmanufacturing/core/2015/02'
_CONTENT = b'''<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'''
_RELS = b'''<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'''


def _limits(overrides):
    keys = ('file_bytes', 'total_bytes', 'vertices', 'triangles', 'parts', 'memory_bytes')
    result = {k: LIMITS[k] for k in keys}
    require(overrides is None or isinstance(overrides, dict), 'MODEL3D_3MF_LIMIT', 'Limits must be a mapping.')
    for key, value in (overrides or {}).items():
        require(key in result and type(value) is int and 0 < value <= result[key],
                'MODEL3D_3MF_LIMIT', 'Limits must be positive integers no larger than the defaults.')
        result[key] = value
    return result


def _name(value):
    require(isinstance(value, str) and 0 < len(value) <= 4096 and
            all((32 <= ord(c) <= 0xD7FF or
                 0xE000 <= ord(c) <= 0xFFFD or 0x10000 <= ord(c) <= 0x10FFFF) for c in value),
            'MODEL3D_3MF_NAME', 'Names must be bounded valid XML text.')
    return quoteattr(value)


def _color(material):
    require(not set(material) - {'name', 'pbrMetallicRoughness', 'alphaMode'},
            'MODEL3D_3MF_APPEARANCE', 'Only solid base colors are supported.')
    pbr = material.get('pbrMetallicRoughness', {})
    require(not set(pbr) - {'baseColorFactor'} and material.get('alphaMode', 'OPAQUE') == 'OPAQUE',
            'MODEL3D_3MF_APPEARANCE', 'Textures, PBR parameters and transparency are unsupported.')
    color = pbr.get('baseColorFactor', [1, 1, 1, 1])
    require(color[3] == 1, 'MODEL3D_3MF_APPEARANCE', 'Only opaque solid colors are supported.')
    def channel(v):
        v = float(v)
        srgb = 12.92*v if v <= 0.0031308 else 1.055*math.pow(v, 1/2.4)-0.055
        return max(0, min(255, int(srgb*255 + 0.5)))
    return '#' + ''.join(f'{channel(v):02X}' for v in color[:3]) + 'FF'


class _BoundedBuffer(io.BytesIO):
    def __init__(self, limit):
        super().__init__(); self.limit = limit

    def write(self, data):
        require(self.tell() + len(data) <= self.limit, 'MODEL3D_3MF_LIMIT', 'Output byte budget exceeded.')
        return super().write(data)


def write_3mf(geometry: Geometry, *, limits=None) -> bytes:
    """Encode static Geometry as a deterministic 3MF package, without file I/O.

    Limits can lower the Model3D ceilings for parts, vertices, triangles,
    memory, member bytes, and total package bytes. Material and mesh order in
    the input determines stable resource IDs. Unsupported appearances fail.
    """
    budget = _limits(limits)
    require(isinstance(geometry, Geometry), 'MODEL3D_3MF_GEOMETRY', 'Expected Geometry.')
    require(len(geometry.meshes) <= budget['parts'], 'MODEL3D_3MF_LIMIT', 'Part budget exceeded.')
    native_limits = {k: budget[k] for k in ('vertices', 'triangles', 'memory_bytes')}
    validate_geometry(geometry, native_limits)
    require(not geometry.images and not geometry.textures and not geometry.samplers and not geometry.extensions_used,
            'MODEL3D_3MF_APPEARANCE', 'Texture resources and extensions are unsupported.')
    for mesh in geometry.meshes:
        require(not mesh.morphs and not mesh.morph_defaults and not set(mesh.attributes) - {'NORMAL'},
                'MODEL3D_3MF_APPEARANCE', 'Morphs and non-normal vertex attributes are unsupported.')
        _name(mesh.name or mesh.id)
    used = sorted({mesh.material for mesh in geometry.meshes})
    colors = [_color(geometry.materials[i]) for i in used]
    names = [_name(geometry.materials[i].get('name') or f'material_{i}') for i in used]
    # Account for conversion copies and ZIP/XML buffers before constructing them.
    estimate = geometry.vertex_count * 256 + geometry.triangle_count * 128 + len(geometry.meshes) * 2048
    require(estimate <= budget['memory_bytes'], 'MODEL3D_3MF_LIMIT', 'Estimated working memory budget exceeded.')
    converted = transform_geometry(geometry, conversion_matrix(target_basis='right-handed-z-up', unit_scale=1000),
                                   limits=native_limits)
    stream = _BoundedBuffer(min(budget['file_bytes'], budget['total_bytes'], budget['memory_bytes'] // 2))
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED) as archive:
        def info(name):
            item = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            item.create_system = 3; item.external_attr = 0o100644 << 16
            return item
        require(max(len(_CONTENT), len(_RELS)) <= budget['file_bytes'], 'MODEL3D_3MF_LIMIT', 'Member byte budget exceeded.')
        archive.writestr(info('[Content_Types].xml'), _CONTENT)
        archive.writestr(info('_rels/.rels'), _RELS)
        with archive.open(info('3D/3dmodel.model'), 'w') as out:
            size = 0
            def emit(value):
                nonlocal size
                data = value.encode('utf-8'); size += len(data)
                require(size <= budget['file_bytes'] and size + len(_CONTENT) + len(_RELS) <= budget['total_bytes'],
                        'MODEL3D_3MF_LIMIT', 'Model byte budget exceeded.')
                out.write(data)
            emit(f'<?xml version="1.0" encoding="UTF-8"?><model xmlns="{_MODEL}" unit="millimeter" xml:lang="en-US"><resources><basematerials id="1">')
            for name, color in zip(names, colors):
                emit(f'<base name={name} displaycolor="{color}"/>')
            emit('</basematerials>')
            indices = {value: index for index, value in enumerate(used)}
            for index, mesh in enumerate(converted.meshes, 2):
                emit(f'<object id="{index}" type="model" name={_name(mesh.name or mesh.id)} pid="1" pindex="{indices[mesh.material]}"><mesh><vertices>')
                for x, y, z in mesh.positions:
                    emit(f'<vertex x="{float(x):.17g}" y="{float(y):.17g}" z="{float(z):.17g}"/>')
                emit('</vertices><triangles>')
                for a, b, c in mesh.triangles:
                    emit(f'<triangle v1="{int(a)}" v2="{int(b)}" v3="{int(c)}"/>')
                emit('</triangles></mesh></object>')
            emit('</resources><build>')
            for index in range(2, len(converted.meshes)+2):
                emit(f'<item objectid="{index}"/>')
            emit('</build></model>')
    return stream.getvalue()
