"""Read a bounded static COLLADA triangle subset into canonical rig geometry.

This reader imports library meshes directly. Scene instancing, controllers and
primitive types other than triangles are intentionally outside its contract.
"""
from pathlib import Path
import math
import re

import numpy as np
from defusedxml import ElementTree as ET
from defusedxml.common import DefusedXmlException

from rig_contracts import merge_limits
from rig_models import Geometry, Mesh, validate_geometry


_NAMESPACES = {'http://www.collada.org/2005/11/COLLADASchema',
               'http://www.collada.org/2008/03/COLLADASchema'}


def read_dae(path, *, limits=None):
    """Read a local COLLADA 1.4/1.5 file; reject unsupported scene placement."""
    limits = merge_limits(limits)
    with Path(path).open('rb') as stream:
        data = stream.read(limits['source_bytes'] + 1)
    if len(data) > limits['source_bytes']:
        raise ValueError('COLLADA source byte budget exceeded')
    try:
        root = ET.fromstring(data, forbid_dtd=True, forbid_entities=True, forbid_external=True)
    except (ET.ParseError, DefusedXmlException) as exc:
        raise ValueError('Unsafe or invalid COLLADA XML') from exc
    match = re.fullmatch(r'\{([^}]+)\}COLLADA', root.tag)
    if not match or match.group(1) not in _NAMESPACES or root.get('version', '')[:3] not in ('1.4', '1.5'):
        raise ValueError('Unsupported COLLADA version or namespace')
    ns = '{' + match.group(1) + '}'
    def tag(name):
        return ns + name
    def one(parent, name):
        items = parent.findall(tag(name))
        if len(items) != 1:
            raise ValueError('Expected one ' + name)
        return items[0]
    def integer(value, label, maximum):
        if value is None or not re.fullmatch(r'[0-9]{1,12}', value):
            raise ValueError('Invalid ' + label)
        result = int(value)
        if result > maximum:
            raise ValueError(label + ' exceeds budget')
        return result
    def local(value):
        if not value or not re.fullmatch(r'#[A-Za-z_][\w.\-]*', value):
            raise ValueError('Only local COLLADA references are supported')
        return value[1:]

    ids = {}
    for element in root.iter():
        ident = element.get('id')
        if ident:
            if ident in ids:
                raise ValueError('Duplicate COLLADA id')
            ids[ident] = element
        for attr in ('source', 'url'):
            if element.get(attr) is not None:
                local(element.get(attr))
    # Even identity scene nodes can imply selection, instancing or nesting. Do not
    # silently return unplaced or unselected library geometry.
    forbidden = ('library_visual_scenes', 'scene', 'library_nodes', 'library_controllers',
                 'library_animations', 'library_animation_clips', 'library_physics_scenes',
                 'translate', 'rotate', 'scale', 'matrix', 'lookat', 'skew',
                 'library_images', 'library_materials', 'library_effects')
    if any(root.find('.//' + tag(name)) is not None for name in forbidden):
        raise ValueError('COLLADA scenes, transforms and controllers are unsupported')
    asset = one(root, 'asset')
    units = asset.findall(tag('unit'))
    axes = asset.findall(tag('up_axis'))
    if len(units) > 1 or len(axes) > 1:
        raise ValueError('Ambiguous asset coordinates')
    try:
        scale = float(units[0].get('meter', '1')) if units else 1.0
    except ValueError as exc:
        raise ValueError('Invalid unit') from exc
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid unit')
    axis = (axes[0].text or '').strip() if axes else 'Y_UP'
    if axis not in ('Y_UP', 'Z_UP'):
        raise ValueError('Unsupported up axis')

    library = one(root, 'library_geometries')
    meshes = []
    total_vertices = total_triangles = 0
    for geometry in library.findall(tag('geometry')):
        if any(child.tag in (tag('spline'), tag('convex_mesh')) for child in geometry):
            raise ValueError('Unsupported geometry type')
        mesh = one(geometry, 'mesh')
        if any(child.tag in {tag(x) for x in ('polylist', 'polygons', 'tristrips', 'trifans', 'lines', 'linestrips')} for child in mesh):
            raise ValueError('Only triangles are supported')
        sources = {e.get('id'): e for e in mesh.findall(tag('source')) if e.get('id')}
        vertices = {e.get('id'): e for e in mesh.findall(tag('vertices')) if e.get('id')}
        for primitive in mesh.findall(tag('triangles')):
            if len(meshes) >= 4096:
                raise ValueError('Mesh primitive budget exceeded')
            count = integer(primitive.get('count'), 'triangle count', limits['triangles'] - total_triangles)
            if not count:
                raise ValueError('Empty triangles')
            inputs = primitive.findall(tag('input'))
            offsets = [integer(i.get('offset', '0'), 'input offset', 63) for i in inputs]
            vertex_inputs = [i for i in inputs if i.get('semantic') == 'VERTEX']
            if len(vertex_inputs) != 1 or not offsets:
                raise ValueError('Expected one vertex input')
            stride = max(offsets) + 1
            vertex_input = vertex_inputs[0]
            vertex = vertices.get(local(vertex_input.get('source')))
            if vertex is None:
                raise ValueError('Missing local vertices')
            pos_inputs = [i for i in vertex.findall(tag('input')) if i.get('semantic') == 'POSITION']
            if len(pos_inputs) != 1:
                raise ValueError('Expected one position input')
            source = sources.get(local(pos_inputs[0].get('source')))
            if source is None:
                raise ValueError('Missing local position source')
            accessor = one(one(source, 'technique_common'), 'accessor')
            array_id = local(accessor.get('source'))
            array = one(source, 'float_array')
            if array.get('id') != array_id:
                raise ValueError('Accessor must reference its local float array')
            array_count = integer(array.get('count'), 'float count', limits['source_bytes'])
            values = (array.text or '').split()
            if len(values) != array_count:
                raise ValueError('Float array count mismatch')
            accessor_stride = integer(accessor.get('stride', '1'), 'accessor stride', 1024)
            offset = integer(accessor.get('offset', '0'), 'accessor offset', array_count)
            size = integer(accessor.get('count'), 'vertex count', limits['vertices'] - total_vertices)
            params = accessor.findall(tag('param'))
            if accessor_stride < 3 or len(params) < 3 or len(params) > accessor_stride or [p.get('name') for p in params[:3]] != ['X', 'Y', 'Z'] or any(p.get('type') != 'float' for p in params[:3]):
                raise ValueError('Unsupported position accessor layout')
            if not size or offset + (size - 1) * accessor_stride + len(params) > array_count:
                raise ValueError('Accessor exceeds float array')
            try:
                raw = np.asarray(values, dtype=np.float64)
            except ValueError as exc:
                raise ValueError('Invalid float array') from exc
            positions = np.array([raw[offset + i * accessor_stride:offset + i * accessor_stride + 3] for i in range(size)]) * scale
            if axis == 'Z_UP':
                positions = positions[:, [0, 2, 1]] * [1, 1, -1]
            p = one(primitive, 'p')
            tokens = (p.text or '').split()
            if len(tokens) != count * 3 * stride:
                raise ValueError('Triangle index count mismatch')
            indices = [integer(token, 'index', 2**31 - 1) for token in tokens]
            vertex_offset = integer(vertex_input.get('offset', '0'), 'vertex offset', 63)
            triangles = np.asarray(indices, dtype=np.int64).reshape(count * 3, stride)[:, vertex_offset].reshape(count, 3)
            meshes.append(Mesh(id='dae-' + str(len(meshes)), positions=positions, triangles=triangles.copy()))
            total_vertices += size
            total_triangles += count
    result = Geometry(meshes, materials=[{}])
    validate_geometry(result, limits)
    return result
