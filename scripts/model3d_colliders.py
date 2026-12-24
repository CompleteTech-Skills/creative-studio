"""Build closed convex collision proxies for a triangle mesh, one hull or one hull per part.

The hull is computed in NumPy with exact integer arithmetic, so it needs no geometry
library and never returns a gap, a fold or a point left outside. A hull fills every
hollow of its part: a ring becomes a disk. The record shows both volumes.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from rig_errors import RigError, require, slug

try:
    import numpy as np
    from model3d_interchange import export_mesh
    from model3d_topology import _limits
    from rig_models import Geometry, Mesh, validate_geometry
except ImportError:
    if __name__ != '__main__':
        raise
    print(json.dumps(dict(ok=False, error=RigError(
        'MODEL3D_DEPENDENCY', 'Install requirements-rig.txt for collider generation.', stage='collider').report),
        indent=2), file=sys.stderr)
    raise SystemExit(2)

from model3d_collider_contracts import (KIND, MAX_HULLS, MAX_VERTICES, PARTS, SHAPES, VERSION, combine,
                                        validate_colliders)
from model3d_contracts import IDENTIFIER_PATTERN

_MATERIAL = dict(name='collider', pbrMetallicRoughness=dict(
    baseColorFactor=[.2, .7, 1., 1.], metallicFactor=0., roughnessFactor=.65))
_GRID = 21          # Bits per coordinate. Derived points stay below 24 bits, which float32 stores exactly.
_SPLIT = 26         # Plane normals reach 52 bits, so they are split to keep sums inside int64.


# Exact convex hull -----------------------------------------------------------------------------

def _split(values):
    return values >> _SPLIT, values & ((1 << _SPLIT) - 1)


class _Planes:
    """Outward planes through integer triangles, with exact point-side tests."""

    def __init__(self, corners):
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        self.normals = np.cross(b - a, c - a)
        self.high, self.low = _split(self.normals)
        self.offsets = (self.high * a).sum(axis=1), (self.low * a).sum(axis=1)

    def heights(self, points, chosen=slice(None)):
        """Exact heights over the chosen planes as (high, low) words, ordered by high, then low."""
        high = points @ self.high[chosen].T - self.offsets[0][chosen]
        carry, low = _split(points @ self.low[chosen].T - self.offsets[1][chosen])
        return high + carry, low

    def above(self, points, chosen=slice(None)):
        high, low = self.heights(points, chosen)
        return (high > 0) | ((high == 0) & (low > 0))


def _farthest(high, low):
    """Index of the largest height; among equals the last, which is an extreme point of sorted input."""
    best = np.flatnonzero(high == high.max())
    best = best[low[best] == low[best].max()]
    return int(best[-1])


def _first_tetrahedron(points):
    a, b = 0, len(points) - 1
    normal = np.cross(points - points[a], points[b] - points[a]).astype(np.float64)
    c = int(np.argmax((normal * normal).sum(axis=1)))
    planes = _Planes(points[None, [a, b, c]])
    high, low = (word[:, 0] for word in planes.heights(points))
    d = _farthest(high, low)
    if high[d] == low[d] == 0:
        b, c = c, b  # Nothing above: look from the other side.
        high, low = (word[:, 0] for word in _Planes(points[None, [a, b, c]]).heights(points))
        d = _farthest(high, low)
    require(high[d] > 0 or low[d] > 0, 'MODEL3D_COLLIDER_FLAT', 'The points have no volume.', stage='collider')
    return [(a, c, b), (a, b, d), (b, c, d), (c, a, d)]


def _quickhull(points):
    """Triangles of the hull of sorted, distinct integer points, wound outward.

    Points on a face or an edge are not outside, so every test is strict and exact. The
    removed faces therefore always form one patch with one closed outline.
    """
    faces, planes, outside, owner = [], [], [], {}

    def add(triangles, candidates):
        table = _Planes(points[np.array(triangles)])
        for start in range(0, len(triangles), 16):
            block = slice(start, start + 16)
            above = table.above(points[candidates], block)
            first = np.where(above.any(axis=1), above.argmax(axis=1), -1)
            for i, triangle in enumerate(triangles[block]):
                index = len(faces)
                faces.append(triangle)
                outside.append(candidates[first == i])
                for edge in zip(triangle, triangle[1:] + triangle[:1]):
                    owner[edge] = index
            candidates = candidates[first < 0]
        corner = points[[triangle[0] for triangle in triangles]].tolist()
        for normal, origin in zip(table.normals.tolist(), corner):
            planes.append((*normal, sum(n * x for n, x in zip(normal, origin))))

    add(_first_tetrahedron(points), np.arange(len(points)))
    todo = list(range(4))
    while todo:
        start = todo.pop()
        if faces[start] is None or not len(outside[start]):
            continue
        waiting = outside[start]
        apex = int(waiting[_farthest(*(word[:, 0] for word in
                                       _Planes(points[None, list(faces[start])]).heights(points[waiting])))])
        x, y, z = points[apex].tolist()
        seen, stack, outline = {start}, [start], []
        while stack:
            face = faces[stack.pop()]
            for edge in zip(face, face[1:] + face[:1]):
                other = owner[edge[::-1]]
                if other in seen:
                    continue
                a, b, c, offset = planes[other]
                if a * x + b * y + c * z > offset:
                    seen.add(other)
                    stack.append(other)
                else:
                    outline.append(edge)
        orphans = np.concatenate([outside[face] for face in sorted(seen)])
        for face in seen:
            for edge in zip(faces[face], faces[face][1:] + faces[face][:1]):
                del owner[edge]
            faces[face] = outside[face] = None
        first = len(faces)
        add([(a, b, apex) for a, b in sorted(outline)], orphans[orphans != apex])
        todo.extend(range(first, len(faces)))
    return np.array([face for face in faces if face is not None], dtype=np.int64)


def _hull(points):
    """Hull of integer points as (corner points, triangles); only true corners remain."""
    points = np.unique(points, axis=0)
    while True:
        faces = _quickhull(points)
        normals = _Planes(points[faces]).normals
        normals //= np.gcd.reduce(normals, axis=1)[:, None]
        # A point in the middle of a face or an edge touches only one or two distinct planes.
        plane = np.unique(normals, axis=0, return_inverse=True)[1].reshape(-1)
        touching = np.unique(np.stack([faces.reshape(-1), np.repeat(plane, 3)], axis=1), axis=0)[:, 0]
        corners, counts = np.unique(touching, return_counts=True)
        points = points[corners[counts > 2]]
        if (counts > 2).all():
            return points, np.searchsorted(corners, faces)


# Source parts ----------------------------------------------------------------------------------

@dataclass
class _Part:
    name: str
    meshes: list[str]
    points: np.ndarray      # Integer grid coordinates, distinct.
    triangles: np.ndarray
    step: float             # Meters per grid unit.


def _on_grid(points, thickness):
    """Round to a power-of-two grid that float32 can store, so files and records agree exactly."""
    reach = max(float(np.abs(points).max()), thickness)
    step = 2. ** (math.ceil(math.log2(reach)) - _GRID)
    return np.rint(points / step).astype(np.int64), step


def _components(points, triangles, step):
    """Label triangles by connected surface; corners within one micrometer count as shared."""
    parent = np.arange(len(points))

    def join(links):
        nonlocal parent
        while True:
            roots = parent[links]
            low = roots.min(axis=1)
            if (roots == low[:, None]).all():
                return
            np.minimum.at(parent, roots.reshape(-1), np.repeat(low, links.shape[1]))
            while (parent[parent] != parent).any():
                parent = parent[parent]

    join(triangles)
    if parent[triangles].any():  # More than one part: facets may have separate, slightly different corners.
        size = max(4, math.ceil(2e-6 / step) + 2)
        for shift in np.ndindex(2, 2, 2):
            # Two points closer than half a cell share a cell in at least one of the shifted grids.
            cells = (points + np.array(shift) * (size // 2)) // size
            _, first, inverse = np.unique(cells, axis=0, return_index=True, return_inverse=True)
            join(np.stack([np.arange(len(points)), first[inverse.reshape(-1)]], axis=1))
    return parent[triangles[:, 0]]


def _parts(geometry, mode, thickness):
    """Split the geometry into named parts, in the order of the source triangles."""
    groups = {}
    for mesh in geometry.meshes:
        # A glTF node or OBJ object with several materials arrives as several meshes.
        key = (mesh.source_node,) if mesh.source_node >= 0 else mesh.name or (mesh.id,)
        groups.setdefault(None if mode == 'model' else key, []).append(mesh)
    result = []
    for meshes in groups.values():
        offsets = np.cumsum([0] + [len(mesh.positions) for mesh in meshes])
        triangles = np.concatenate([np.asarray(mesh.triangles, dtype=np.int64) + offset
                                    for mesh, offset in zip(meshes, offsets)])
        origin = np.repeat(np.arange(len(meshes)), [len(mesh.triangles) for mesh in meshes])
        grid, step = _on_grid(np.concatenate([np.asarray(mesh.positions, dtype=np.float64) for mesh in meshes]),
                              thickness)
        grid, welded = np.unique(grid, axis=0, return_inverse=True)
        triangles = welded.reshape(-1)[triangles]
        labels = _components(grid, triangles, step) if mode == 'component' else np.zeros(len(triangles), np.int64)
        _, first, labels = np.unique(labels, return_index=True, return_inverse=True)
        require(len(result) + len(first) <= MAX_HULLS, 'MODEL3D_COLLIDER_COUNT', 'The model has too many parts.',
                stage='collider', expected=MAX_HULLS, correction='Use one hull per object or for the whole model.')
        base = 'model' if mode == 'model' else meshes[0].name or meshes[0].id
        for number, label in enumerate(np.argsort(first), 1):
            faces = triangles[labels == label]
            used, faces = np.unique(faces, return_inverse=True)
            result.append(_Part(base if len(first) == 1 else f'{base}_{number}',
                                [meshes[i].id for i in np.unique(origin[labels == label])],
                                grid[used], faces.reshape(-1, 3), step))
    return result


def _identifiers(names):
    """Portable unique IDs that end in _col, as game and physics importers expect."""
    result = []
    for name in names:
        base = re.sub(r'[^A-Za-z0-9._-]+', '-', name).strip('-._')[:100] or 'part'
        value, number = base + '_col', 2
        while value in result:
            value, number = f'{base}-{number}_col', number + 1
        result.append(value)
    return result


# Proxy shapes ----------------------------------------------------------------------------------

def _thicken(points, minimum):
    """Extend a flat, thin or needle-like point set to the minimum size along its own axes."""
    local = points - points.mean(axis=0)
    axes = np.linalg.eigh(local.T @ local)[1].T
    changed = False
    for axis in axes:
        along = local @ axis
        missing = minimum - (along.max() - along.min())
        if missing > 0:
            shift = np.rint(axis * (missing / 2)).astype(np.int64)
            points = np.unique(np.concatenate([points, points + shift, points - shift]), axis=0)
            changed = True
    return points, changed


def _box(points, faces, oriented):
    """Smallest box found around a hull: axis-aligned, or flush with one of its faces and edges."""
    low, high = points.min(axis=0), points.max(axis=0)
    signs = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    aligned = _hull(np.where(signs, high, low))
    if not oriented:
        return aligned
    corners = points[faces].astype(np.float64)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    # The largest faces give the best boxes; this also bounds the work for dense hulls.
    chosen = np.argsort(-np.linalg.norm(normals, axis=1), kind='stable')[:512]
    normal = np.repeat(normals[chosen], 3, axis=0)
    edge = (np.roll(corners[chosen], -1, axis=1) - corners[chosen]).reshape(-1, 3)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    edge /= np.linalg.norm(edge, axis=1)[:, None]
    frames = np.stack([normal, edge, np.cross(normal, edge)], axis=1)
    best = float(np.prod((high - low).astype(np.float64))), None
    center = (low + high) / 2
    local = points - center
    for frame in frames:
        along = local @ frame.T
        bottom, top = along.min(axis=0), along.max(axis=0)
        size = float(np.prod(top - bottom))
        if size < best[0] * (1 - 1e-6):
            best = size, (frame, bottom, top)
    if best[1] is None:
        return aligned
    frame, bottom, top = best[1]
    # Rounding to the grid moves a corner by less than one step, so one step of margin keeps every point inside.
    corner = np.where(signs, top + 1, bottom - 1) @ frame + center
    return _hull(np.rint(corner).astype(np.int64))


def _moments(points, triangles):
    """Volume, center of mass and unit-density inertia about it, integrated over tetrahedra."""
    origin = points.mean(axis=0)
    corners = (points - origin)[triangles]
    volumes = np.einsum('ij,ij->i', corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6
    volume = float(volumes.sum())
    if volume <= 0:
        return volume, None, None
    total = corners.sum(axis=1)
    center = (volumes[:, None] * total).sum(axis=0) / (4 * volume)
    second = (np.einsum('i,ij,ik->jk', volumes, total, total)
              + np.einsum('i,inj,ink->jk', volumes, corners, corners)) / 20 - volume * np.outer(center, center)
    second = (second + second.T) / 2
    return volume, center + origin, np.trace(second) * np.eye(3) - second


def _source_volume(part):
    """Volume inside the source surface, or null when it is open or wound inconsistently."""
    start, end = part.triangles.reshape(-1), np.roll(part.triangles, -1, axis=1).reshape(-1)
    count = len(part.points)
    if not np.array_equal(np.sort(start * count + end), np.sort(end * count + start)):
        return None
    volume = _moments(part.points * part.step, part.triangles)[0]
    return volume if volume > 0 else None


# Public API ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ColliderSet:
    """Collider meshes and their measurements, without file records."""
    geometry: Geometry
    record: dict


def _number(value, low, high, message):
    require(type(value) in (int, float) and low <= value <= high, 'MODEL3D_COLLIDER_POLICY', message,
            stage='collider')
    return float(value)


def generate_colliders(geometry, *, parts='component', shape='hull', min_thickness_m=1e-4, density_kg_m3=1000.,
                       limits=None):
    """Return one closed convex mesh per part of the geometry, in the same coordinates.

    A part is a connected surface, an object (one glTF node or OBJ object), or the whole
    model. Every triangle corner of a part lies inside its proxy, up to max_outside_m.
    """
    limits = _limits(limits)
    require(isinstance(geometry, Geometry), 'MODEL3D_COLLIDER_INPUT', 'Expected native geometry.', stage='collider')
    validate_geometry(geometry, limits)
    require(parts in PARTS, 'MODEL3D_COLLIDER_POLICY', 'Choose component, object or model parts.', stage='collider')
    require(shape in SHAPES, 'MODEL3D_COLLIDER_POLICY', 'Choose the hull, obb or aabb shape.', stage='collider')
    settings = dict(parts=parts, shape=shape, min_thickness_m=_number(
        min_thickness_m, 1e-6, 1, 'The minimum thickness must be between 0.000001 and 1 meter.'),
        density_kg_m3=_number(density_kg_m3, 1e-3, 1e6, 'The density must be between 0.001 and 1000000 kg/m3.'))
    for mesh in geometry.meshes:
        require(not mesh.morphs, 'MODEL3D_COLLIDER_MOVING', 'A fixed collider cannot follow morph targets.',
                asset=mesh.id, stage='collider', correction='Bake the wanted shape into the mesh first.')
        require(float(np.abs(mesh.positions).max()) <= 1e6, 'MODEL3D_COLLIDER_NUMERIC',
                'Coordinates must stay within 1000 kilometers of the origin.', asset=mesh.id, stage='collider')
    require((geometry.vertex_count + geometry.triangle_count) * 400 <= limits['memory_bytes'], 'RIG_LIMIT_MEMORY',
            'Collider generation would exceed the memory budget.', stage='collider')
    found = _parts(geometry, parts, settings['min_thickness_m'])
    meshes, records = [], []
    for part, name in zip(found, _identifiers([part.name for part in found])):
        # Far from the origin the grid is coarser than the wanted thickness; keep a few steps.
        minimum = max(settings['min_thickness_m'] / part.step, 16)
        points, thickened = _thicken(part.points, minimum)
        points, triangles = _hull(points)
        if shape != 'hull':
            points, triangles = _box(points, triangles, shape == 'obb')
        require(len(points) <= MAX_VERTICES, 'MODEL3D_COLLIDER_SIZE', 'A hull has too many vertices for a collider.',
                asset=name, stage='collider', expected=MAX_VERTICES, observed=len(points),
                correction='Simplify the model first, or use a box shape.')
        points = points * part.step
        volume, center, inertia = _moments(points, triangles)
        mass = volume * settings['density_kg_m3']
        meshes.append(Mesh(name, points, triangles, name=name))
        records.append(dict(
            id=name, source_meshes=part.meshes, vertices=len(points), triangles=len(triangles), boundary_edges=0,
            volume=volume, mass_kg=mass, center_of_mass=center.tolist(),
            inertia_approx=(inertia * settings['density_kg_m3']).tolist(), source_volume=_source_volume(part),
            # Rounding to the grid moves a point by at most half a step along each axis.
            thickened=thickened, max_outside_m=part.step * math.sqrt(3) / 2))
    result = Geometry(meshes, [dict(_MATERIAL)])
    validate_geometry(result, limits)
    return ColliderSet(result, dict(tool=dict(name='creative-studio', version=VERSION), settings=settings,
                                    hull_count=len(records), **combine(records), colliders=records))


def physics_body(colliders, *, asset, material='default', collider_id='collider'):
    """Return the mass and colliders fields of a dynamic physics_contracts PhysicsBody.

    Shapes keep the model coordinates, so the body takes the transform of the model.
    asset is the ID of the world's geometry asset, material the ID of its physical material.
    """
    from physics_contracts import PhysicsError, validate_contract
    require(isinstance(colliders, ColliderSet), 'MODEL3D_COLLIDER_INPUT', 'Expected generated colliders.',
            stage='collider')

    def transform():
        return dict(translation=[0., 0., 0.], rotation=[0., 0., 0., 1.])

    shapes = [dict(type='convex-hull', source=asset, vertices=mesh.positions.tolist(),
                   triangles=mesh.triangles.tolist()) for mesh in colliders.geometry.meshes]
    shape = shapes[0] if len(shapes) == 1 else dict(
        type='compound', children=[dict(transform=transform(), shape=item) for item in shapes])
    collider = dict(id=collider_id, transform=transform(), shape=shape, material=material, group=1,
                    mask=2**32 - 1, sensor=False)
    code = None
    try:
        validate_contract(collider, 'Collider')
    except PhysicsError as exc:
        code = exc.diagnostic.code
    # Raised here, not in the handler, so that no rejected value travels along in the chain.
    require(code is None, 'MODEL3D_COLLIDER_PHYSICS', 'The physics contract refuses this collider.', stage='collider',
            observed=code)
    return dict(mass=dict(kilograms=colliders.record['mass_kg'], center_of_mass=colliders.record['center_of_mass'],
                          inertia=colliders.record['inertia_approx']), colliders=[collider])


def _new_directory(destination, name):
    """Check the record ID and the destination; return the destination in its resolved parent."""
    require(isinstance(name, str) and re.fullmatch(IDENTIFIER_PATTERN, name) is not None, 'MODEL3D_COLLIDER_POLICY',
            'The ID needs 1 to 128 letters, digits, dots, colons, hyphens or underscores.', stage='collider')
    destination = Path(destination).absolute()
    destination = destination.parent.resolve(strict=True) / destination.name
    require(not os.path.lexists(destination), 'MODEL3D_EXPORT_EXISTS', 'The destination must not exist.',
            stage='collider')
    return destination


def _publish(colliders, destination, name, version, format, material, source, limits):
    from atomic_publish import _rename_no_replace
    destination = _new_directory(destination, name)
    body = physics_body(colliders, asset=name, material=material)
    stage = Path(tempfile.mkdtemp(prefix='.model3d-colliders-', dir=destination.parent))
    try:
        def payload(path):
            data = (stage / path).read_bytes()
            return dict(path=path, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))

        def write(path, value, **options):
            (stage / path).write_text(json.dumps(value, allow_nan=False, **options) + '\n', encoding='utf-8',
                                      newline='\n')

        export_mesh(colliders.geometry, stage / 'model', format=format, limits=limits)
        write('physics.json', body)
        record = validate_colliders(dict(
            schema_version=1, kind=KIND, id=name, version=version, source=source,
            model=payload('model/model.' + format), physics=payload('physics.json'), **colliders.record))
        write('colliders.json', record, indent=2)
        _rename_no_replace(stage, destination)
        return record
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def export_colliders(colliders, destination, *, name, version='1.0.0', format='glb', material='default',
                     source=None, limits=None):
    """Publish model/, physics.json and colliders.json as one new directory; return the record.

    source is null or the name, sha256 and bytes of the file that the geometry came from.
    """
    require(isinstance(colliders, ColliderSet), 'MODEL3D_COLLIDER_INPUT', 'Expected generated colliders.',
            stage='collider')
    try:
        return _publish(colliders, destination, name, version, format, material, source, limits)
    except (OSError, RuntimeError):
        pass  # Path loops raise either type. The system error holds local paths, so do not chain it.
    raise RigError('MODEL3D_IO', 'Cannot write the destination.', stage='collider')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Write convex collision proxies of one unrigged model.')
    parser.add_argument('--file', required=True, help='GLB, glTF or OBJ model, or a packed .blend file.')
    parser.add_argument('--destination', required=True, help='New directory for the colliders; never replaced.')
    parser.add_argument('--id', help='Identifier of the collider record (default: from the file name).')
    parser.add_argument('--scale', type=float, default=1., help='Meters per source unit.')
    parser.add_argument('--parts', choices=PARTS, default='component',
                        help='One proxy per connected surface, per object, or for the whole model.')
    parser.add_argument('--shape', choices=SHAPES, default='hull',
                        help='Convex hull, oriented box or axis-aligned box.')
    parser.add_argument('--min-thickness', type=float, default=1e-4, help='Meters to which flat parts are thickened.')
    parser.add_argument('--density', type=float, default=1000., help='Kilograms per cubic meter, for mass and inertia.')
    parser.add_argument('--material', default='default', help='ID of the physical material named in physics.json.')
    parser.add_argument('--format', choices=['glb', 'gltf', 'obj'], default='glb')
    parser.add_argument('--blender', help='Blender file for .blend input; default HATCH_BLENDER, then PATH.')
    args = parser.parse_args(argv)
    try:
        from rig_source_snapshot import import_snapshot
        name = slug(Path(args.file).stem) if args.id is None else args.id
        _new_directory(args.destination, name)  # Fail before the slow part.
        with import_snapshot(args.file, scale=args.scale, blender=args.blender) as snapshot:
            model = snapshot.model
            require(model.skeleton is None and not model.weights and not model.clips, 'MODEL3D_COLLIDER_MOVING',
                    'A fixed collider cannot follow a skinned or animated model.', stage='collider')
            entry = snapshot.provenance['source_entry']
            source = next(dict(name=item['path'], sha256=item['sha256'], bytes=item['bytes'])
                          for item in snapshot.source_records if item['path'] == entry)
            colliders = generate_colliders(model.geometry, parts=args.parts, shape=args.shape,
                                           min_thickness_m=args.min_thickness, density_kg_m3=args.density)
        record = export_colliders(colliders, args.destination, name=name, format=args.format,
                                  material=args.material, source=source)
        print(json.dumps(record, indent=2, allow_nan=False))
        return 0
    except RigError as exc:
        report = exc.report
    except ImportError:
        report = RigError('MODEL3D_DEPENDENCY', 'Install requirements-rig.txt, and Pillow for textured models.',
                          stage='collider').report
    except (OSError, RuntimeError):
        report = RigError('MODEL3D_IO', 'Cannot read the model or write the destination.', stage='collider').report
    print(json.dumps(dict(ok=False, error=report), indent=2), file=sys.stderr)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
