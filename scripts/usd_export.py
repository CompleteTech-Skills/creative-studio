"""Deterministic ASCII USD for static, canonical rig geometry.

Geometry is already in metres, Y up. Native UVs use the glTF top-left
convention; USD's st coordinates use the bottom-left convention. This
writer does not export materials, skins, morphs, animation, or scene nodes.
"""
from __future__ import annotations

import io
import json
import math
import re

from rig_models import Geometry, validate_geometry


DEFAULT_MAX_BYTES = 64 * 1024 * 1024
_FLOAT_MAX = 3.4028234663852886e38


def export_usda(geometry: Geometry, *, max_bytes: int = DEFAULT_MAX_BYTES) -> bytes:
    """Return a bounded USDA document for a validated static Geometry.

    Mesh order and per-vertex indices are retained, including split seam
    vertices. Mesh names are made into unique ASCII prim identifiers; the
    source label and mesh id are retained separately on each prim.
    """
    if not isinstance(geometry, Geometry):
        raise TypeError('Expected static Geometry; rig assets and animation are unsupported')
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError('Output byte limit must be a positive integer')
    validate_geometry(geometry)
    if any(mesh.morphs or mesh.morph_defaults for mesh in geometry.meshes):
        raise ValueError('USD static export does not support morph targets')

    out = io.BytesIO()

    def write(text):
        data = text.encode('ascii')
        if out.tell() + len(data) > max_bytes:
            raise ValueError('USD output byte limit exceeded')
        out.write(data)

    def quoted(value):
        if not isinstance(value, str):
            raise ValueError('Mesh label and id must be strings')
        # Avoid building an unbounded escaped label before checking the budget.
        if len(value) > max_bytes - out.tell():
            raise ValueError('USD output byte limit exceeded')
        return json.dumps(value, ensure_ascii=True)

    def number(value):
        value = float(value)
        if not math.isfinite(value) or abs(value) > _FLOAT_MAX:
            raise ValueError('USD float value out of range')
        return format(value, '.17g') if value else '0'

    def array(prefix, values, formatter, suffix='\n'):
        write(prefix + '[')
        for index, item in enumerate(values):
            if index:
                write(', ')
            write(formatter(item))
        write(']' + suffix)

    def vector(row):
        return '(' + ', '.join(number(v) for v in row) + ')'

    used = set()
    write('#usda 1.0\n(\n    defaultPrim = "Root"\n    metersPerUnit = 1\n    upAxis = "Y"\n)\n\ndef Xform "Root"\n{\n')
    for mesh in geometry.meshes:
        label = mesh.name or mesh.id
        # Bound the work and temporary allocation for both original strings.
        display = quoted(label)
        mesh_id = quoted(mesh.id)
        base = re.sub(r'[^A-Za-z0-9_]', '_', label) or '_'
        if base[0].isdigit():
            base = '_' + base
        name = base
        suffix = 2
        while name in used:
            name = base + '_' + str(suffix)
            suffix += 1
        used.add(name)
        write('    def Mesh "' + name + '" (\n        displayName = ' + display + '\n    )\n    {\n')
        write('        custom string sourceMeshId = ' + mesh_id + '\n')
        write('        uniform token subdivisionScheme = "none"\n')
        array('        int[] faceVertexCounts = ', mesh.triangles, lambda _: '3')
        array('        int[] faceVertexIndices = ', (v for row in mesh.triangles for v in row), lambda v: str(int(v)))
        array('        point3f[] points = ', mesh.positions, vector)
        if 'NORMAL' in mesh.attributes:
            array('        normal3f[] normals = ', mesh.attributes['NORMAL'], vector,
                  ' (\n            interpolation = "vertex"\n        )\n')
        if 'TEXCOORD_0' in mesh.attributes:
            array('        texCoord2f[] primvars:st = ', mesh.attributes['TEXCOORD_0'],
                  lambda uv: vector((uv[0], 1.0 - float(uv[1]))),
                  ' (\n            interpolation = "vertex"\n        )\n')
        write('    }\n')
    write('}\n')
    return out.getvalue()
