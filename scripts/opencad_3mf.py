"""Deterministic, bounded 3MF Core output for static solid-colored geometry.

Positions are canonical Y-up meters. Colors are glTF linear RGB converted to
8-bit sRGB; 3MF base materials cannot retain glTF PBR shading. This writer
produces bytes only and does not admit files or implement a 3MF reader.
"""
from __future__ import annotations

from decimal import Decimal
import io
import math
import zipfile

import numpy as np
from xml.sax.saxutils import quoteattr

from model3d_contracts import LIMITS
from model3d_coordinates import conversion_matrix, transform_geometry
from model3d_topology import _closed_volume_sign
from rig_mesh_precision import exact_coordinates, face_vectors, preserves_face_winding
from rig_errors import require
from rig_models import Geometry, Mesh, validate_geometry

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


def _checked_name(value):
    require(isinstance(value, str) and 0 < len(value) <= 4096 and
            all((32 <= ord(c) <= 0xD7FF or
                 0xE000 <= ord(c) <= 0xFFFD or 0x10000 <= ord(c) <= 0x10FFFF) for c in value),
            'MODEL3D_3MF_NAME', 'Names must be bounded valid XML text.')
    return value


def _color(material):
    require(not set(material) - {'name', 'pbrMetallicRoughness', 'alphaMode'},
            'MODEL3D_3MF_APPEARANCE', 'Only solid base colors are supported.')
    pbr = material.get('pbrMetallicRoughness', {})
    require(not set(pbr) - {'baseColorFactor', 'metallicFactor', 'roughnessFactor'}
            and material.get('alphaMode', 'OPAQUE') == 'OPAQUE',
            'MODEL3D_3MF_APPEARANCE', 'Textures and transparency are unsupported.')
    # Both factors default to 1 in glTF. Match the explicit Model3D diffuse profile.
    require(pbr.get('metallicFactor') == 0 and pbr.get('roughnessFactor') == 0.65,
            'MODEL3D_3MF_APPEARANCE', '3MF requires explicit metallicFactor=0 and roughnessFactor=0.65.')
    color = pbr.get('baseColorFactor', [1, 1, 1, 1])
    require(color[3] == 1, 'MODEL3D_3MF_APPEARANCE', 'Only opaque solid colors are supported.')
    def channel(v):
        v = float(v)
        srgb = 12.92*v if v <= 0.0031308 else 1.055*math.pow(v, 1/2.4)-0.055
        return max(0, min(255, int(srgb*255 + 0.5)))
    return '#' + ''.join(f'{channel(v):02X}' for v in color[:3]) + 'FF'


def _material_cost(materials, budget):
    # Charge the whole table before native validation or deepcopy. The allowance
    # includes binding sets, container copies, and one expanded name per
    # string (up to six characters for &quot; at four bytes each).
    require(isinstance(materials, list), 'MODEL3D_3MF_GEOMETRY', 'Materials must be a list.')
    cost = 0
    def visit(value, depth):
        nonlocal cost
        require(depth <= 64, 'MODEL3D_3MF_LIMIT', 'Material nesting is too deep.')
        require(value is None or isinstance(value, (dict, list, tuple, str, int, float, bool)),
                'MODEL3D_3MF_GEOMETRY', 'Material metadata must be JSON-compatible.')
        cost += 512 + (24 * len(value) if isinstance(value, str) else 0)
        require(cost <= budget, 'MODEL3D_3MF_LIMIT', 'Material memory budget exceeded.')
        if isinstance(value, dict):
            for key, child in value.items():
                visit(key, depth + 1)
                visit(child, depth + 1)
        elif isinstance(value, (list, tuple)):
            for child in value:
                visit(child, depth + 1)
    visit(materials, 0)
    return cost


def _check_array(values, kinds):
    # Native validation calls asarray, so check the row cost without coercion.
    require(type(values) is np.ndarray and values.ndim == 2 and values.shape[1] == 3
            and values.dtype.kind in kinds, 'MODEL3D_3MF_GEOMETRY',
            'Expected numeric Nx3 NumPy arrays with integer triangle indices.')


def _conversion_geometry(meshes):
    # transform_geometry deep-copies its input. Leave caller-owned metadata
    # and caches behind. One empty material satisfies native validation.
    parts = []
    for index, mesh in enumerate(meshes):
        attributes = {}
        if dict.__len__(mesh.attributes):
            attributes['NORMAL'] = dict.__getitem__(mesh.attributes, 'NORMAL')
        parts.append(Mesh(str(index), mesh.positions, mesh.triangles, attributes=attributes))
    return Geometry(parts, [{}])


# Nested shells can overlap at every level of both trees. Bound traversal
# separately from the more expensive exact arithmetic on candidate faces.
_MAX_CAVITY_BOX_TESTS = 2_000_000
_MAX_CAVITY_EXACT_TESTS = 50_000


class _CavityBudget:
    def __init__(self):
        self.boxes = _MAX_CAVITY_BOX_TESTS
        self.exact = _MAX_CAVITY_EXACT_TESTS

    def box_test(self):
        require(self.boxes > 0, 'MODEL3D_3MF_LIMIT', 'Cavity box comparison budget exceeded.')
        self.boxes -= 1

    def exact_test(self):
        require(self.exact > 0, 'MODEL3D_3MF_LIMIT', 'Exact cavity comparison budget exceeded.')
        self.exact -= 1


class _BoxTree:
    """Index shell or face bounds without building a table of all pairs."""

    def __init__(self, lower, upper, indices):
        self.low = lower[indices].min(axis=0)
        self.high = upper[indices].max(axis=0)
        self.children = ()
        if len(indices) <= 8:
            self.items = [(lower[i], upper[i], i) for i in indices]
        else:
            lo, hi = self.low.tolist(), self.high.tolist()
            axis = max(range(3), key=lambda k: hi[k] - lo[k])
            mid = len(indices) // 2
            order = indices[np.argpartition(lower[indices, axis], mid)]
            self.children = (_BoxTree(lower, upper, order[:mid]),
                             _BoxTree(lower, upper, order[mid:]))

    def overlapping(self, low, high, budget):
        budget.box_test()
        if (self.high < low).any() or (self.low > high).any():
            return
        if self.children:
            for child in self.children:
                yield from child.overlapping(low, high, budget)
        else:
            for lo, hi, index in self.items:
                budget.box_test()
                if (hi >= low).all() and (lo <= high).all():
                    yield index


def _triangles_touch(first, second):
    # Separating axes for two triangles are the face normals and the
    # cross products of edge pairs. Coplanar faces also need in-plane axes.
    def cross(a, b):
        return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])

    def edges(points):
        return [tuple(x - y for x, y in zip(p, q)) for p, q in zip(points, points[1:] + points[:1])]

    def separated(axis):
        def projection(p):
            return p[0]*axis[0] + p[1]*axis[1] + p[2]*axis[2]
        a, b = list(map(projection, first)), list(map(projection, second))
        return max(a) < min(b) or max(b) < min(a)

    a, b = edges(first), edges(second)
    n, m = cross(a[0], a[1]), cross(b[0], b[1])
    if separated(n) or separated(m):
        return False
    if not any(cross(n, m)):
        return not any(separated(cross(n, edge)) for edge in a + b)
    return not any(separated(cross(u, v)) for u in a for v in b)


def _ray_crossing(point, triangle):
    """Signed crossing of the +Z ray from a point off the surface."""
    a, b, c = triangle
    area = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    if not area:
        return 0
    if area < 0:
        b, c = c, b
    height = 0
    for p, q, opposite in ((a, b, c), (b, c, a), (c, a, b)):
        dx, dy = q[0]-p[0], q[1]-p[1]
        weight = dx*(point[1]-p[1]) - dy*(point[0]-p[0])
        # Perturb projected hits by (+epsilon, +epsilon²) symbolically.
        # Adjacent triangles then agree on which one owns a shared edge.
        if weight < 0 or (weight == 0 and (dy > 0 or (dy == 0 and dx < 0))):
            return 0
        height += weight * (opposite[2] - point[2])
    return (1 if area > 0 else -1) if height > 0 else 0


def _check_cavities(mesh, groups, cavities, budget):
    faces = mesh.positions[mesh.triangles]
    lower, upper = faces.min(axis=1), faces.max(axis=1)
    low = np.array([lower[group].min(axis=0) for group in groups])
    high = np.array([upper[group].max(axis=0) for group in groups])
    shells = _BoxTree(low, high, np.arange(len(groups)))
    trees = {}

    def tree(i):
        if i not in trees:
            trees[i] = _BoxTree(lower, upper, np.asarray(groups[i]))
        return trees[i]

    checked = set()
    for i in cavities:
        origin = faces[groups[i][0], 0]
        point, = exact_coordinates(origin[None, :])
        winding = 0
        for j in shells.overlapping(low[i], high[i], budget):
            if i == j:
                continue
            # A single point suffices only for disjoint surfaces. Contact
            # is symmetric, but each cavity still needs its own winding.
            if j not in checked:
                small, large = sorted((i, j), key=lambda k: len(groups[k]))
                for f in groups[small]:
                    for g in tree(large).overlapping(lower[f], upper[f], budget):
                        budget.exact_test()
                        require(not _triangles_touch(exact_coordinates(faces[f]), exact_coordinates(faces[g])),
                                'MODEL3D_3MF_SOLID', 'Cavity walls must not touch or cross another shell.')
            if (low[j] < origin).all() and (origin < high[j]).all():
                end = origin.copy()
                end[2] = high[j, 2]
                for face in tree(j).overlapping(origin, end, budget):
                    budget.exact_test()
                    winding += _ray_crossing(point, exact_coordinates(faces[face]))
        require(winding > 0, 'MODEL3D_3MF_SOLID', 'An inward shell must lie inside positive material.')
        checked.add(i)


def _shell_groups(mesh):
    triangles = mesh.triangles
    require(len(triangles) >= 4, 'MODEL3D_3MF_SOLID', 'A solid needs at least four triangles.')
    _, logs = face_vectors(mesh.positions, triangles)
    require(np.isfinite(logs).all(), 'MODEL3D_3MF_SOLID', 'Solid faces must have nonzero area.')
    edges = {}
    parent = list(range(len(triangles)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for face, triangle in enumerate(triangles):
        a, b, c = (int(v) for v in triangle)
        for u, v in ((a, b), (b, c), (c, a)):
            key = (min(u, v), max(u, v))
            refs = edges.setdefault(key, [])
            refs.append((face, u < v))
            require(len(refs) <= 2, 'MODEL3D_3MF_SOLID', 'Solid edges must be paired.')
    for refs in edges.values():
        require(len(refs) == 2 and refs[0][1] != refs[1][1],
                'MODEL3D_3MF_SOLID', 'Solid edges must have opposite paired uses.')
        parent[root(refs[0][0])] = root(refs[1][0])
    groups = {}
    for face in range(len(triangles)):
        groups.setdefault(root(face), []).append(face)
    return list(groups.values())


def _solid(mesh, cavity_budget):
    # Release edge and face-vector storage before indexing any cavity walls.
    groups = _shell_groups(mesh)
    signs = {}
    cavities = []
    for index, group in enumerate(groups):
        # The volume helper scales every supplied position, so keep indices local.
        vertex_ids, inverse = np.unique(mesh.triangles[group], return_inverse=True)
        sign = _closed_volume_sign(mesh.positions[vertex_ids], inverse.reshape(-1, 3))
        require(sign != 0, 'MODEL3D_3MF_SOLID', 'Closed components must have nonzero volume.')
        # Conversion preserves face order, so the first face identifies the shell.
        signs[group[0]] = sign
        if sign < 0:
            cavities.append(index)
    if cavities:
        # Positive fill counts all enclosing shells, including other voids.
        require(len(cavities) < len(groups), 'MODEL3D_3MF_SOLID', 'A solid needs an outward shell.')
        _check_cavities(mesh, groups, cavities, cavity_budget)
    return signs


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
    the input determines stable resource IDs. Positions and normals must be
    real numeric Nx3 NumPy arrays. Position elements must be at most 64
    bits wide. Triangles must be integer Nx3 NumPy arrays. Vertex attributes
    must be a dictionary containing at most NORMAL. Each assigned material
    must be opaque and specify metallicFactor=0 and roughnessFactor=0.65
    in pbrMetallicRoughness. An omitted baseColorFactor means white.
    Inward shells must be strictly enclosed in positive material of the same
    mesh. Cavity walls may not touch or intersect other shells. Conversion
    must preserve each shell's orientation. All meshes share a limit of
    2,000,000 bounding box tests and 50,000 exact contact or ray tests
    across the source and converted cavity checks.
    """
    budget = _limits(limits)
    require(isinstance(geometry, Geometry), 'MODEL3D_3MF_GEOMETRY', 'Expected Geometry.')
    require(isinstance(geometry.meshes, (list, tuple)), 'MODEL3D_3MF_GEOMETRY', 'Expected a mesh sequence.')
    require(len(geometry.meshes) <= budget['parts'], 'MODEL3D_3MF_LIMIT', 'Part budget exceeded.')
    resources = (geometry.images, geometry.textures, geometry.samplers, geometry.extensions_used)
    require(all(isinstance(items, (list, tuple)) and not items for items in resources),
            'MODEL3D_3MF_APPEARANCE', 'Texture resources and extensions are unsupported.')
    for mesh in geometry.meshes:
        _check_array(mesh.positions, 'fiu')
        # Source solid checks precede float64 conversion. Wider floats can
        # require thousands of bytes per denominator in an exact volume batch.
        require(mesh.positions.dtype.itemsize <= 8, 'MODEL3D_3MF_GEOMETRY',
                'Position elements must be at most 64 bits wide.')
        _check_array(mesh.triangles, 'iu')
        require(type(mesh.source_node) is int, 'MODEL3D_3MF_GEOMETRY',
                'Mesh source_node must be an integer.')
        require(all(isinstance(table, dict) and dict.__len__(table) == 0
                    for table in (mesh.morphs, mesh.morph_defaults)),
                'MODEL3D_3MF_APPEARANCE', 'Morphs are unsupported.')
        attributes = mesh.attributes
        # General mappings can allocate a union of backing keys just to count them.
        require(isinstance(attributes, dict), 'MODEL3D_3MF_APPEARANCE',
                'Vertex attributes must be a dictionary.')
        count = dict.__len__(attributes)
        require(count == 0 or (count == 1 and dict.__contains__(attributes, 'NORMAL')),
                'MODEL3D_3MF_APPEARANCE', 'Non-normal vertex attributes are unsupported.')
        if count:
            normals = dict.__getitem__(attributes, 'NORMAL')
            _check_array(normals, 'fiu')
            require(normals.shape == mesh.positions.shape, 'MODEL3D_3MF_GEOMETRY',
                    'Expected one normal per vertex.')
    material_cost = _material_cost(geometry.materials, budget['memory_bytes'])
    metadata_cost = sum(_material_cost([mesh.id, mesh.name, mesh.region], budget['memory_bytes'])
                        for mesh in geometry.meshes)
    estimate = (geometry.vertex_count * 512 + geometry.triangle_count * 2560
                + len(geometry.meshes) * 4096 + material_cost + metadata_cost)
    require(estimate <= budget['memory_bytes'], 'MODEL3D_3MF_LIMIT', 'Estimated working memory budget exceeded.')
    native_limits = {k: budget[k] for k in ('vertices', 'triangles', 'memory_bytes')}
    validate_geometry(geometry, native_limits)
    used = sorted({mesh.material for mesh in geometry.meshes})
    object_names = [_checked_name(mesh.name or mesh.id) for mesh in geometry.meshes]
    material_names = [_checked_name(geometry.materials[i].get('name') or f'material_{i}') for i in used]
    # Quote only at emission. In addition to the expanded text charged
    # above, reserve a quoted copy and an encoded copy for the longest name.
    longest = max(len(name) for name in object_names + material_names)
    estimate += 2 * (6 * longest + 2) * 4
    require(estimate <= budget['memory_bytes'], 'MODEL3D_3MF_LIMIT', 'Name memory budget exceeded.')
    cavity_budget = _CavityBudget()
    source_signs = [_solid(mesh, cavity_budget) for mesh in geometry.meshes]
    colors = [_color(geometry.materials[i]) for i in used]
    matrix = conversion_matrix(target_basis='right-handed-z-up', unit_scale=1000)
    converted = transform_geometry(_conversion_geometry(geometry.meshes), matrix, limits=native_limits)
    for source, target, signs in zip(geometry.meshes, converted.meshes, source_signs):
        # The inverse rotation is an exact axis permutation and sign change.
        canonical = target.positions[:, [0, 2, 1]] * [1, 1, -1]
        require(preserves_face_winding(source.positions, source.triangles, canonical, target.triangles),
                'MODEL3D_3MF_SOLID', 'Coordinate conversion collapsed or flipped a face.')
        require(_solid(target, cavity_budget) == signs, 'MODEL3D_3MF_SOLID',
                'Coordinate conversion reversed the orientation of a shell.')
    # Reserve space for both the ZIP buffer and the returned bytes.
    remaining = budget['memory_bytes'] - estimate
    stream = _BoundedBuffer(min(budget['file_bytes'], budget['total_bytes'], remaining // 2))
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
            emit(f'<?xml version="1.0" encoding="UTF-8"?><model xmlns="{_MODEL}" unit="millimeter" xml:lang="und"><resources><basematerials id="1">')
            for name, color in zip(material_names, colors):
                emit(f'<base name={quoteattr(name)} displaycolor="{color}"/>')
            emit('</basematerials>')
            indices = {value: index for index, value in enumerate(used)}
            for index, (source, mesh, name) in enumerate(zip(geometry.meshes, converted.meshes, object_names), 2):
                emit(f'<object id="{index}" type="model" name={quoteattr(name)} pid="1" pindex="{indices[source.material]}"><mesh><vertices>')
                # Round-tripping through float64 can hide a collapsed face or
                # volume in XML. Keep the exact coordinates checked by _solid.
                for point in mesh.positions:
                    x, y, z = (Decimal.from_float(float(v)) for v in point)
                    emit(f'<vertex x="{x:f}" y="{y:f}" z="{z:f}"/>')
                emit('</vertices><triangles>')
                for a, b, c in mesh.triangles:
                    emit(f'<triangle v1="{int(a)}" v2="{int(b)}" v3="{int(c)}"/>')
                emit('</triangles></mesh></object>')
            emit('</resources><build>')
            for index in range(2, len(converted.meshes)+2):
                emit(f'<item objectid="{index}"/>')
            emit('</build></model>')
    return stream.getvalue()
