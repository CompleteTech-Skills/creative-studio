"""Bounded Stanford PLY 1.0 meshes and point clouds, ASCII or binary little-endian.

A PLY file has no materials, object names, units, axes or color encoding. The
reader reports every property it does not use; the writer refuses data that the
file cannot hold. Texture coordinates flip between PLY's bottom-left origin and
the native top-left origin, as in the OBJ importer.
"""
from __future__ import annotations

from array import array
from dataclasses import dataclass, field, replace
import io
from pathlib import Path
import struct
import tempfile

import numpy as np

from atomic_publish import _rename_no_replace
from model3d_contracts import LIMITS
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError, normalize_root, open_payload, require, slug
from rig_models import Geometry, Mesh, validate_geometry

ENCODINGS = ('ascii', 'binary_little_endian')
COLOR_ENCODINGS = ('srgb', 'linear')
MAX_HEADER_BYTES = 64 * 1024
MAX_LINE_BYTES = 64 * 1024
MAX_ELEMENTS = 64
MAX_PROPERTIES = 256
MAX_LISTS = 8
MAX_CORNERS = 256
_SIZED = dict(char='i1', uchar='u1', short='i2', ushort='u2', int='i4', uint='u4', float='f4', double='f8')
_TYPES = {**_SIZED, 'int8': 'i1', 'uint8': 'u1', 'int16': 'i2', 'uint16': 'u2',
          'int32': 'i4', 'uint32': 'u4', 'float32': 'f4', 'float64': 'f8'}
_STRUCT = dict(i1='b', u1='B', i2='h', u2='H', i4='i', u4='I', f4='f', f8='d')
_POSITION, _NORMAL, _RGB = ('x', 'y', 'z'), ('nx', 'ny', 'nz'), ('red', 'green', 'blue')
_UV = (('s', 't'), ('u', 'v'), ('texture_u', 'texture_v'))
_CORNERS = ('vertex_indices', 'vertex_index')


@dataclass
class _Property:
    name: str
    type: str
    count_type: str | None = None  # Set only for list properties.


@dataclass
class _Element:
    name: str
    count: int
    properties: list[_Property] = field(default_factory=list)


@dataclass
class PlyModel:
    """One decoded file. A point cloud is a mesh with zero triangles."""
    mesh: Mesh
    encoding: str
    ignored: list[str]
    split_vertices: int = 0  # Copies added where faces of different colors met.

    @property
    def is_point_cloud(self) -> bool:
        return len(self.mesh.triangles) == 0

    def geometry(self) -> Geometry:
        """Return canonical geometry with a neutral diffuse material."""
        require(not self.is_point_cloud, 'MODEL3D_PLY_POINT_CLOUD',
                'A point cloud has no faces, so it is not canonical triangle geometry.', stage='model3d')
        return Geometry([self.mesh], [_material()])


def _material():
    return dict(name='PLY material', pbrMetallicRoughness=dict(metallicFactor=0., roughnessFactor=.65))


def _check(condition, code, message, **details):
    require(condition, 'MODEL3D_PLY_' + code, message, stage='model3d', **details)


def _limits(overrides):
    require(overrides is None or isinstance(overrides, dict), 'MODEL3D_LIMITS', 'Limits must be an object.')
    result = {key: LIMITS[key] for key in ('file_bytes', 'vertices', 'triangles', 'memory_bytes')}
    for key, value in (overrides or {}).items():
        require(key in result and type(value) is int and 0 < value <= LIMITS[key], 'MODEL3D_LIMITS',
                'PLY limits must be known names with positive whole values no higher than the Model3D limits.',
                asset=str(key))
        result[key] = value
    return result


def _budget(observed, expected, label):
    _check(observed <= expected, 'LIMIT', 'PLY ' + label + ' limit exceeded.', expected=expected, observed=observed)


def _validate(mesh, limits):
    """Apply the native geometry checks; a stand-in face lets them cover point clouds."""
    triangles = mesh.triangles if len(mesh.triangles) else np.zeros((1, 3), dtype=np.int64)
    validate_geometry(Geometry([replace(mesh, triangles=triangles, material=0)], [_material()]),
                      {**DEFAULT_LIMITS, **{key: limits[key] for key in ('vertices', 'triangles', 'memory_bytes')}})


# Header -------------------------------------------------------------------

def _header(stream, limits):
    encoding, elements, used = None, [], 0
    while True:
        line = stream.readline(MAX_HEADER_BYTES + 1 - used)
        used += len(line)
        _check(used <= MAX_HEADER_BYTES, 'HEADER', 'PLY header exceeds 64 KiB.')
        if used == len(line):
            _check(line in (b'ply\n', b'ply\r\n'), 'HEADER', 'File does not start with a PLY signature line.')
            continue
        _check(line.endswith(b'\n'), 'HEADER', 'PLY header ends before end_header.')
        words = line.split()
        if words and words[0] in (b'comment', b'obj_info'):
            continue
        try:
            words = [word.decode('ascii') for word in words]
        except UnicodeDecodeError as exc:
            raise RigError('MODEL3D_PLY_HEADER', 'PLY header declarations must be ASCII.', stage='model3d') from exc
        if words[:1] == ['format']:
            _check(encoding is None and not elements, 'HEADER', 'PLY needs one format line before its elements.')
            _check(len(words) == 3 and words[1] in ENCODINGS and words[2] == '1.0', 'FORMAT',
                   'Only ascii and binary_little_endian PLY 1.0 files are supported.')
            encoding = words[1]
        elif words[:1] == ['element']:
            _check(encoding is not None and len(elements) < MAX_ELEMENTS, 'HEADER',
                   'PLY element is misplaced, or there are too many.')
            _check(len(words) == 3 and words[2].isdigit() and len(words[2]) <= 18
                   and words[1] not in [element.name for element in elements],
                   'HEADER', 'PLY elements need a unique name and a whole count.')
            elements.append(_Element(words[1], int(words[2])))
        elif words[:1] == ['property']:
            _check(bool(elements), 'HEADER', 'PLY property comes before any element.')
            if words[1:2] == ['list']:
                _check(len(words) == 5 and words[2] in _TYPES and _TYPES[words[2]][0] in 'iu' and words[3] in _TYPES,
                       'HEADER', 'PLY list property is malformed.')
                item = _Property(words[4], _TYPES[words[3]], _TYPES[words[2]])
            else:
                _check(len(words) == 3 and words[1] in _TYPES, 'HEADER', 'PLY property is malformed.')
                item = _Property(words[2], _TYPES[words[1]])
            properties = elements[-1].properties
            _check(item.name not in [other.name for other in properties] and len(properties) < MAX_PROPERTIES
                   and sum(other.count_type is not None for other in properties) < MAX_LISTS,
                   'HEADER', 'PLY properties must be unique within an element and bounded in number.')
            properties.append(item)
        else:
            _check(words == ['end_header'], 'HEADER', 'Unknown PLY header line.')
            break
    _check(encoding is not None, 'HEADER', 'PLY header has no format line.')
    counts = {element.name: element.count for element in elements}
    _check(counts.get('vertex', 0) > 0, 'HEADER', 'PLY file has no vertices.')
    _budget(counts['vertex'], limits['vertices'], 'vertex')
    _budget(counts.get('face', 0), limits['triangles'], 'face')
    _budget(sum(counts.values()) - counts['vertex'] - counts.get('face', 0), limits['triangles'], 'other element')
    _check(all(element.properties for element in elements), 'HEADER', 'Every PLY element needs a property.')
    return encoding, elements


def _group(names, group, label):
    found = [name for name in group if name in names]
    _check(len(found) in (0, len(group)), 'PROPERTY', 'PLY ' + label + ' properties are incomplete.')
    return tuple(found)


def _layout(elements):
    """Choose the used properties and name everything else for the caller."""
    vertex = next(element for element in elements if element.name == 'vertex')
    _check(all(item.count_type is None for item in vertex.properties), 'PROPERTY',
           'PLY vertices with list properties are not supported.')
    names = {item.name for item in vertex.properties}
    _check(set(_POSITION) <= names, 'PROPERTY', 'PLY vertices need x, y and z.')
    color = _group(names, _RGB, 'color')
    if color and 'alpha' in names:
        color += ('alpha',)
    uvs = [pair for pair in _UV if _group(names, pair, 'texture coordinate')]
    _check(len(uvs) <= 1, 'PROPERTY', 'PLY vertices have more than one set of texture coordinates.')
    used = dict(POSITION=_POSITION, NORMAL=_group(names, _NORMAL, 'normal'), COLOR_0=color,
                TEXCOORD_0=uvs[0] if uvs else ())
    corners, face_color = None, ()
    face = next((element for element in elements if element.name == 'face'), None)
    if face is not None and face.count:
        lists = [item for item in face.properties if item.name in _CORNERS]
        _check(len(lists) == 1 and lists[0].count_type is not None and lists[0].type[0] in 'iu', 'PROPERTY',
               'PLY faces need one integer vertex_indices or vertex_index list.')
        corners = lists[0].name
        if not color:
            # Vertex colors win when a file has both; the face colors are then reported.
            names = {item.name for item in face.properties if item.count_type is None}
            face_color = _group(names, _RGB, 'face color')
            if face_color and 'alpha' in names:
                face_color += ('alpha',)
    kept = {('vertex', name) for group in used.values() for name in group}
    kept |= {('face', name) for name in (corners, *face_color)}
    ignored = [element.name + '.' + item.name for element in elements for item in element.properties
               if element.count and (element.name, item.name) not in kept]
    return used, corners, face_color, ignored


# Body ---------------------------------------------------------------------

class _Faces:
    """Polygon loops, charged against the triangle budget before they are stored."""

    def __init__(self, triangles):
        self.limit, self.triangles = triangles, 0
        self.sizes, self.corners = array('H'), array('d')

    def reserve(self, size, faces=1):
        _check(3 <= size <= MAX_CORNERS, 'FACE', 'PLY faces need 3-256 vertices.')
        self.triangles += (size - 2) * faces
        _budget(self.triangles, self.limit, 'triangle')

    def add(self, corners):
        self.sizes.append(len(corners))
        self.corners.extend(corners)


def _truncated(element):
    return RigError('MODEL3D_PLY_TRUNCATED', 'PLY data ends inside element ' + element.name + '.', stage='model3d')


def _collected(values, element, columns):
    """Turn values gathered in file order into one column per requested name."""
    order = [item.name for item in element.properties if item.name in columns]
    table = np.frombuffer(values, dtype='f8').reshape(-1, len(columns))
    return table[:, [order.index(name) for name in columns]]


def _ascii_element(stream, element, columns, corners, faces):
    """Read one row per line. Numbers become float64, which holds every PLY type."""
    properties = element.properties
    picked = [i for i, item in enumerate(properties) if item.name in columns]
    values = array('d')
    fixed = all(item.count_type is None for item in properties)
    for _ in range(element.count):
        line = stream.readline(MAX_LINE_BYTES + 1)
        _check(len(line) <= MAX_LINE_BYTES, 'DATA', 'PLY data line exceeds 64 KiB.')
        if not line.endswith(b'\n'):
            raise _truncated(element)
        try:
            row = list(map(float, line.split()))
        except ValueError as exc:
            raise RigError('MODEL3D_PLY_DATA', 'PLY data holds something that is not a number.', stage='model3d',
                           asset=element.name) from exc
        # Python also reads digit separators such as 1_000, which PLY does not have.
        _check(b'_' not in line, 'DATA', 'PLY data holds something that is not a number.', asset=element.name)
        at = len(properties)
        if fixed:
            values.extend([row[i] for i in picked] if len(row) == at else ())
        else:
            at = 0
            for item in properties:
                size = 1
                if item.count_type is not None and at < len(row):
                    size = row[at]
                    _check(0 <= size <= np.iinfo(item.count_type).max and size == int(size), 'DATA',
                           'PLY list length is invalid.', asset=element.name)
                    size, at = int(size), at + 1
                    if element.name == 'face' and item.name == corners:
                        faces.reserve(size)
                        faces.add(row[at:at + size])
                elif item.name in columns:
                    values.extend(row[at:at + 1])
                at += size
        _check(at == len(row), 'DATA', 'PLY data line has the wrong number of values.', asset=element.name)
    return _collected(values, element, columns) if columns else None


def _table_columns(table, element, columns):
    index = {item.name: 'p%d' % i for i, item in enumerate(element.properties)}
    with np.errstate(invalid='ignore'):  # A signaling NaN is refused later, with the others.
        return np.stack([table[index[name]].astype('f8') for name in columns], axis=1) if columns else None


def _row_type(element, sizes=None):
    fields = []
    for i, item in enumerate(element.properties):
        if item.count_type is None:
            fields.append(('p%d' % i, '<' + item.type))
        else:
            fields += [('n%d' % i, '<' + item.count_type), ('p%d' % i, '<' + item.type, (sizes[i],))]
    return np.dtype(fields)


def _binary_element(payload, offset, element, columns, corners, faces):
    """Return the used scalar columns and the next offset, checking lengths before reading."""
    properties = element.properties
    smallest = sum(np.dtype(item.count_type or item.type).itemsize for item in properties)
    if element.count * smallest > len(payload) - offset:
        raise _truncated(element)
    lists = [i for i, item in enumerate(properties) if item.count_type is not None]
    if not lists:
        table = np.frombuffer(payload, _row_type(element), element.count, offset) if columns else None
        columns = _table_columns(table, element, columns)
        return columns, offset + element.count * smallest
    if element.name == 'face' and len(lists) == 1 and element.count:
        # Most files hold faces of one size: read those as a single table.
        i = lists[0]
        lead = sum(np.dtype(item.type).itemsize for item in properties[:i])
        size = int(np.frombuffer(payload, '<' + properties[i].count_type, 1, offset + lead)[0])
        if 3 <= size <= MAX_CORNERS:
            row = _row_type(element, {i: size})
            if element.count * row.itemsize <= len(payload) - offset:
                table = np.frombuffer(payload, row, element.count, offset)
                if np.all(table['n%d' % i] == size):
                    faces.reserve(size, element.count)
                    faces.sizes.extend([size] * element.count)
                    faces.corners.frombytes(table['p%d' % i].astype('f8').tobytes())
                    return _table_columns(table, element, columns), offset + element.count * row.itemsize
    steps, values = [], array('d')
    for item in properties:
        width = np.dtype(item.type).itemsize
        if item.count_type is not None:
            wanted = element.name == 'face' and item.name == corners
            steps.append((struct.Struct('<' + _STRUCT[item.count_type]), _STRUCT[item.type], width, wanted))
        elif item.name in columns:
            steps.append(struct.Struct('<' + _STRUCT[item.type]))
        elif steps and type(steps[-1]) is int:
            steps[-1] += width
        else:
            steps.append(width)
    try:
        for _ in range(element.count):
            for step in steps:
                if type(step) is int:
                    offset += step
                    continue
                if type(step) is struct.Struct:
                    values.extend(step.unpack_from(payload, offset))
                    offset += step.size
                    continue
                counter, code, width, wanted = step
                size = counter.unpack_from(payload, offset)[0]
                offset += counter.size
                _check(size >= 0, 'DATA', 'PLY list length is invalid.', asset=element.name)
                if wanted:
                    faces.reserve(size)
                    faces.add(struct.unpack_from('<%d%s' % (size, code), payload, offset))
                offset += size * width
    except struct.error as exc:
        raise _truncated(element) from exc
    if offset > len(payload):
        raise _truncated(element)
    return _collected(values, element, columns) if columns else None, offset


# Conversion ---------------------------------------------------------------

def _in_type(values, kind, label):
    """Refuse text numbers outside their declared type, NaN and infinity."""
    bounds = np.finfo(kind) if kind[0] == 'f' else np.iinfo(kind)
    valid = np.all((values >= bounds.min) & (values <= bounds.max))
    _check(valid and (kind[0] == 'f' or np.all(values == np.floor(values))), 'DATA',
           'PLY ' + label + ' values are not finite numbers of their declared type.')


def _unit_normals(normals):
    """Keep unit vectors exactly as stored so that repeated roundtrips do not drift."""
    largest = np.abs(normals).max(axis=1, keepdims=True)
    _check(np.all(largest > 1e-8), 'NORMAL', 'PLY normals cannot be zero.')
    scaled = normals / largest
    length = np.linalg.norm(scaled, axis=1, keepdims=True)
    with np.errstate(over='ignore'):
        stored = np.abs(length * largest - 1) <= 1e-6
    return np.where(stored, normals, scaled / length)


def _native_colors(values, kinds, encoding):
    """Scale stored colors to [0, 1], make them linear and fill in opaque alpha."""
    values = values.copy()
    for i, kind in enumerate(kinds):
        _check(kind in ('u1', 'u2', 'f4', 'f8'), 'COLOR', 'PLY colors must be uchar, ushort or floating point.')
        values[:, i] /= 1 if kind[0] == 'f' else np.iinfo(kind).max
    _check(np.all((values >= 0) & (values <= 1)), 'COLOR', 'Floating-point PLY colors must be in [0, 1].')
    alpha = values[:, 3:] if values.shape[1] == 4 else np.ones((len(values), 1))
    return np.concatenate([_decode_color(values[:, :3], encoding), alpha], axis=1)


def with_face_colors(mesh: Mesh, colors, *, limits: dict | None = None) -> Mesh:
    """Return a copy whose COLOR_0 shows one linear RGB or RGBA color per triangle.

    COLOR_0 belongs to vertices, and Blender's PLY importer shows only vertex
    colors. Where triangles of different colors share a vertex, each further color
    gets its own copy of it, placed after the original vertices. Vertices outside
    every triangle become white.
    """
    limits, colors = _limits(limits), np.asarray(colors)
    _validate(mesh, limits)
    _check(not mesh.morphs and 'COLOR_0' not in mesh.attributes, 'COLOR',
           'Face colors need a mesh without vertex colors or morphs.')
    _check(len(mesh.triangles) > 0 and colors.ndim == 2 and colors.shape[0] == len(mesh.triangles)
           and colors.shape[1] in (3, 4) and colors.dtype.kind == 'f' and np.all((colors >= 0) & (colors <= 1)),
           'COLOR', 'Face colors need one RGB or RGBA row in [0, 1] for each triangle.')
    if colors.shape[1] == 3:
        colors = np.concatenate([colors, np.ones((len(colors), 1))], axis=1)
    palette, ids = np.unique(colors.astype('f8'), axis=0, return_inverse=True)
    # One key for each pair of vertex and color, sorted by vertex.
    keys = mesh.triangles.astype(np.int64) * len(palette) + ids.reshape(-1, 1)
    pairs, corner = np.unique(keys, return_inverse=True)
    owner, color = pairs // len(palette), pairs % len(palette)
    first = np.r_[True, owner[1:] != owner[:-1]]
    copies, count = owner[~first], len(mesh.positions)
    output_count = count + len(copies)
    _budget(output_count, limits['vertices'], 'vertex')
    # Match validate_geometry's fourfold estimate before copying the arrays.
    row_bytes = sum(values.nbytes // count for values in (mesh.positions, *mesh.attributes.values()))
    allocation = output_count * (row_bytes + 4 * np.dtype('f8').itemsize) + mesh.triangles.size * np.dtype('i8').itemsize
    require(allocation * 4 <= limits['memory_bytes'], 'RIG_LIMIT_MEMORY',
            'Estimated geometry processing allocation exceeds the memory budget.', observed=allocation * 4)
    index = owner.copy()
    index[~first] = count + np.arange(len(copies))
    shown = np.ones((output_count, 4))
    shown[index] = palette[color]
    attributes = {key: np.concatenate([values, values[copies]]) for key, values in mesh.attributes.items()}
    return replace(mesh, positions=np.concatenate([mesh.positions, mesh.positions[copies]]),
                   triangles=index[corner].reshape(-1, 3), attributes={**attributes, 'COLOR_0': shown})


def _decode_color(values, encoding):
    if encoding == 'linear':
        return values
    return np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)


def _encode_color(values, encoding):
    if encoding == 'linear':
        return values
    return np.where(values <= .0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - .055)


def _require_convex(points, precision):
    """Accept a loop only if fanning it from its first corner stays inside it."""
    with np.errstate(all='ignore'):
        uncertainty = np.abs(points) * precision * .5
        points = points - points[:, :1]
        extent = np.abs(points).max(axis=(1, 2), keepdims=True)
        points = points / extent
        fans = np.cross(points[:, 1:-1], points[:, 2:])
        normal = fans.sum(axis=1)
        length = np.linalg.norm(normal, axis=1)
        normal = normal / length[:, None]

        # In the average plane, rays from the centroid must advance strictly
        # through one revolution. Repeated corners and retraced edges cannot
        # pass this check, even if every local turn has the same sign.
        points -= np.einsum('ijk,ik->ij', points, normal)[:, :, None] * normal[:, None]
        rays = points - points.mean(axis=1, keepdims=True)
        following = np.roll(rays, -1, axis=1)
        sine = np.einsum('ijk,ik->ij', np.cross(rays, following), normal)
        cosine = np.einsum('ijk,ijk->ij', rays, following)
        valid = (length > 1e-12) & np.all(sine > 0, axis=1)
        valid &= np.isclose(np.arctan2(sine, cosine).sum(axis=1), 2 * np.pi)

        # The fan itself must keep its winding. Allow only arithmetic
        # roundoff here, even when the stored coordinates are imprecise.
        radii = np.linalg.norm(points[:, 1:], axis=2)
        roundoff = 16 * np.finfo(float).eps * radii[:, :-1] * radii[:, 1:]
        valid &= np.all(np.einsum('ijk,ik->ij', fans, normal) >= -roundoff, axis=1)

        # Bound each projected endpoint error by summing the contributions
        # of its coordinate axes. A constant offset along the normal drops out.
        axis_lengths = np.linalg.norm(np.cross(normal[:, None], np.eye(3)), axis=2)
        error = np.einsum('ijk,ik->ij', uncertainty / extent, axis_lengths)
        edges = np.roll(points, -1, axis=1) - points
        sizes = np.linalg.norm(edges, axis=2)
        relative = (error + np.roll(error, -1, axis=1)) / sizes
        directions = edges / sizes[:, :, None]
        following = np.roll(directions, -1, axis=1)
        turns = np.arctan2(np.einsum('ijk,ik->ij', np.cross(directions, following), normal),
                           np.einsum('ijk,ijk->ij', directions, following))
        # Allow rounding on straight runs, never a substantial inward turn.
        slack = np.minimum(.05, relative + np.roll(relative, -1, axis=1) + 1e-14)
        valid &= np.all(turns >= -slack, axis=1)
    _check(np.all(valid), 'POLYGON', 'PLY polygons must be convex and have area; triangulate this mesh first.')


def _triangles(faces, positions, precision):
    sizes = np.frombuffer(faces.sizes, dtype='u2').astype(np.int64)
    corners = np.frombuffer(faces.corners, dtype='f8').astype(np.int64)
    first, target = np.cumsum(sizes) - sizes, np.cumsum(sizes - 2) - (sizes - 2)
    result = np.empty((faces.triangles, 3), dtype=np.int64)
    for size in np.unique(sizes):
        members = np.flatnonzero(sizes == size)
        block = max(1, 2**18 // int(size))
        for start in range(0, len(members), block):
            chosen = members[start:start + block]
            loops = corners[first[chosen][:, None] + np.arange(size)]
            if size > 3:
                _require_convex(positions[loops], precision)
            fan = np.stack([np.repeat(loops[:, :1], size - 2, axis=1), loops[:, 1:-1], loops[:, 2:]], axis=2)
            result[target[chosen][:, None] + np.arange(size - 2)] = fan
    return result


def parse_ply(payload: bytes, *, name: str = 'mesh', color_encoding: str = 'srgb', limits: dict | None = None) -> PlyModel:
    """Decode one mesh or point cloud. Positions keep the file's units and axes.

    PLY does not say how colors are encoded. Native COLOR_0 is linear, so state
    'linear' when the file's red, green and blue are not sRGB. Alpha is linear.

    Face colors become COLOR_0 as with_face_colors describes, so faces stay flat.
    """
    limits = _limits(limits)
    _check(isinstance(payload, bytes), 'DATA', 'PLY payload must be bytes.')
    _check(color_encoding in COLOR_ENCODINGS, 'COLOR', 'Color encoding must be srgb or linear.')
    _budget(len(payload), limits['file_bytes'], 'file byte')
    stream = io.BytesIO(payload)
    encoding, elements = _header(stream, limits)
    used, corners, face_color, ignored = _layout(elements)
    wanted = [column for group in used.values() for column in group]
    faces, table, offset = _Faces(limits['triangles']), None, stream.tell()
    if encoding == 'ascii':
        # Every value needs a digit and a separator, so a false count fails here.
        smallest = sum(2 * element.count * len(element.properties) for element in elements)
        _check(smallest <= len(payload) - offset, 'TRUNCATED', 'PLY data is shorter than its header declares.')
    for element in elements:
        columns = dict(vertex=wanted, face=face_color).get(element.name, ())
        if encoding == 'ascii':
            rows = _ascii_element(stream, element, columns, corners, faces)
            offset = stream.tell()
        else:
            rows, offset = _binary_element(payload, offset, element, columns, corners, faces)
        if element.name == 'vertex':
            table, types = rows, {item.name: item.type for item in element.properties}
        elif element.name == 'face' and corners:
            face_table, face_types = rows, {item.name: item.type for item in element.properties}
    _check(offset == len(payload) or encoding == 'ascii' and not payload[offset:].strip(), 'DATA',
           'PLY file has data after its last element.')
    for i, column in enumerate(wanted):
        _in_type(table[:, i], types[column], column)
    parts, at = {}, 0
    for semantic, group in used.items():
        if group:
            parts[semantic] = table[:, at:at + len(group)].copy()
        at += len(group)
    positions, attributes = parts.pop('POSITION'), {}
    if 'NORMAL' in parts:
        if np.any(parts['NORMAL']):
            attributes['NORMAL'] = _unit_normals(parts['NORMAL'])
        else:
            # Splat and scan tools write zero normals to mean that they have none.
            ignored += ['vertex.' + item for item in _NORMAL]
    if 'COLOR_0' in parts:
        attributes['COLOR_0'] = _native_colors(parts['COLOR_0'], [types[name] for name in used['COLOR_0']], color_encoding)
    if 'TEXCOORD_0' in parts:
        attributes['TEXCOORD_0'] = parts['TEXCOORD_0']
        attributes['TEXCOORD_0'][:, 1] = 1 - attributes['TEXCOORD_0'][:, 1]
    triangles = np.zeros((0, 3), dtype=np.int64)
    if corners:
        indices = np.frombuffer(faces.corners, dtype='f8')
        _in_type(indices, face_types[corners], 'face index')
        _check(np.all((indices >= 0) & (indices < len(positions))), 'INDEX', 'PLY face names a missing vertex.')
        precision = [np.finfo(types[axis]).eps if types[axis][0] == 'f' else 0. for axis in _POSITION]
        triangles = _triangles(faces, positions, precision)
    mesh = Mesh(slug(name), positions, triangles, 0, attributes, name=str(name))
    if face_color:
        for i, column in enumerate(face_color):
            _in_type(face_table[:, i], face_types[column], 'face ' + column)
        colors = _native_colors(face_table, [face_types[column] for column in face_color], color_encoding)
        fans = np.frombuffer(faces.sizes, dtype='u2').astype(np.int64) - 2
        mesh = with_face_colors(mesh, np.repeat(colors, fans, axis=0), limits=limits)
    _validate(mesh, limits)
    return PlyModel(mesh, encoding, ignored, len(mesh.positions) - len(positions))


# Writing ------------------------------------------------------------------

def _writable_mesh(source, limits):
    if isinstance(source, Geometry):
        validate_geometry(source, {**DEFAULT_LIMITS, **{key: limits[key] for key in
                                                        ('vertices', 'triangles', 'memory_bytes')}})
        require(len(source.meshes) == 1 and not source.extensions_used, 'MODEL3D_EXPORT_LOSS',
                'PLY holds one mesh and no glTF extensions; export each mesh to its own file.')
        mesh = source.meshes[0]
        material = source.materials[mesh.material]
        surface = {'baseColorFactor': [1, 1, 1, 1], **material.get('pbrMetallicRoughness', {})}
        neutral = {'baseColorFactor': [1, 1, 1, 1], **_material()['pbrMetallicRoughness']}
        surface['baseColorFactor'] = list(surface['baseColorFactor'])
        require(not set(material) - {'name', 'pbrMetallicRoughness', 'alphaMode'} and surface == neutral
                and material.get('alphaMode', 'OPAQUE') == 'OPAQUE', 'MODEL3D_EXPORT_LOSS',
                'PLY cannot hold this material; pass the Mesh itself to write its shape without one.')
    else:
        require(isinstance(source, Mesh), 'MODEL3D_EXPORT_FORMAT', 'PLY export needs a Mesh or Geometry.')
        mesh = source
        shape = np.shape(mesh.triangles)
        require(len(shape) == 2 and shape[1] == 3, 'RIG_TRIANGLES', 'Triangle indices are invalid.', asset=mesh.id)
        _validate(mesh, limits)
    require(not mesh.morphs and set(mesh.attributes) <= {'NORMAL', 'COLOR_0', 'TEXCOORD_0'}, 'MODEL3D_EXPORT_LOSS',
            'PLY cannot hold morphs, tangents or a second set of texture coordinates.')
    return mesh


def serialize_ply(source: Geometry | Mesh, *, encoding: str = 'binary_little_endian', color_encoding: str = 'srgb',
                  limits: dict | None = None) -> bytes:
    """Encode one mesh, or a point cloud when it has no triangles.

    Positions, normals and texture coordinates are doubles. Positions and unit
    normals roundtrip exactly. Flipping the vertical texture coordinate on write
    and read can introduce rounding in 1 - (1 - v). Colors are rounded to 8 bits
    per channel. Names are not stored.
    """
    limits = _limits(limits)
    _check(encoding in ENCODINGS, 'FORMAT', 'Choose ascii or binary_little_endian.')
    _check(color_encoding in COLOR_ENCODINGS, 'COLOR', 'Color encoding must be srgb or linear.')
    mesh = _writable_mesh(source, limits)
    groups = [(_POSITION, 'double', np.asarray(mesh.positions, dtype='f8'))]
    if 'NORMAL' in mesh.attributes:
        groups.append((_NORMAL, 'double', _unit_normals(np.asarray(mesh.attributes['NORMAL'], dtype='f8'))))
    if 'COLOR_0' in mesh.attributes:
        colors = np.array(mesh.attributes['COLOR_0'], dtype='f8')
        colors[:, :3] = _encode_color(colors[:, :3], color_encoding)
        groups.append((_RGB + ('alpha',), 'uchar', np.rint(np.clip(colors, 0, 1) * 255)))
    if 'TEXCOORD_0' in mesh.attributes:
        uv = np.array(mesh.attributes['TEXCOORD_0'], dtype='f8')
        uv[:, 1] = 1 - uv[:, 1]
        groups.append((_UV[0], 'double', uv))
    count, faces = len(mesh.positions), len(mesh.triangles)
    header = ['ply', 'format ' + encoding + ' 1.0', 'element vertex %d' % count]
    header += ['property %s %s' % (kind, name) for names, kind, _ in groups for name in names]
    if faces:
        header += ['element face %d' % faces, 'property list uchar int vertex_indices']
    head = ('\n'.join(header + ['end_header']) + '\n').encode('ascii')
    if encoding == 'ascii':
        return _ascii_payload(head, groups, mesh.triangles, limits)
    row = np.dtype([(name, '<' + _SIZED[kind]) for names, kind, _ in groups for name in names])
    _budget(len(head) + count * row.itemsize + faces * 13, limits['file_bytes'], 'file byte')
    table = np.empty(count, dtype=row)
    for names, _, values in groups:
        for i, name in enumerate(names):
            table[name] = values[:, i]
    loops = np.empty(faces, dtype=[('n', 'u1'), ('corners', '<i4', (3,))])
    loops['n'], loops['corners'] = 3, mesh.triangles
    return head + table.tobytes() + loops.tobytes()


def _ascii_payload(head, groups, triangles, limits):
    chunks, size = [head], len(head)
    blocks = [(start, False) for start in range(0, len(groups[0][2]), 4096)]
    blocks += [(start, True) for start in range(0, len(triangles), 4096)]
    for start, face in blocks:
        if face:
            lines = ['3 %d %d %d' % tuple(row) for row in np.asarray(triangles[start:start + 4096]).tolist()]
        else:
            # repr is the shortest text that reads back as the same double.
            parts = [[' '.join(str(int(v)) if kind == 'uchar' else repr(v) for v in row)
                      for row in values[start:start + 4096].tolist()] for _, kind, values in groups]
            lines = map(' '.join, zip(*parts))
        chunks.append(('\n'.join(lines) + '\n').encode('ascii'))
        size += len(chunks[-1])
        _budget(size, limits['file_bytes'], 'file byte')
    return b''.join(chunks)


# Files --------------------------------------------------------------------

def read_ply(path: str | Path, *, color_encoding: str = 'srgb', limits: dict | None = None) -> PlyModel:
    """Read one regular file, refusing links and files over the byte limit."""
    path, bounds = Path(path), _limits(limits)
    with open_payload(normalize_root(path.parent), path.name) as (stream, info):
        _budget(info.st_size, bounds['file_bytes'], 'file byte')
        payload = stream.read(info.st_size + 1)
    return parse_ply(payload, name=path.stem, color_encoding=color_encoding, limits=limits)


def write_ply(path: str | Path, source: Geometry | Mesh, *, encoding: str = 'binary_little_endian',
              color_encoding: str = 'srgb', limits: dict | None = None) -> None:
    """Publish a complete new file; an existing file is never replaced."""
    path = Path(path)
    payload = serialize_ply(source, encoding=encoding, color_encoding=color_encoding, limits=limits)
    try:
        with tempfile.TemporaryDirectory(prefix='.model3d-ply-', dir=path.parent) as stage:
            staged = Path(stage) / 'model.ply'
            staged.write_bytes(payload)
            try:
                _rename_no_replace(staged, path)
            except FileExistsError as exc:
                raise RigError('MODEL3D_EXPORT_EXISTS', 'Export destination must not exist.', stage='model3d') from exc
    except OSError as exc:
        raise RigError('MODEL3D_PLY_WRITE', 'Could not write the PLY file.', stage='model3d') from exc
