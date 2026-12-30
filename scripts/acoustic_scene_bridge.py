"""Extract the six interior planes of a supported closed Scene3D room."""

import math
import numpy as np

from scene3d_environment import plan
from scene3d_graph import require

_SURFACES = ('floor', 'ceiling', 'wall-x-negative', 'wall-x-positive',
             'wall-z-negative', 'wall-z-positive')


def _rotate(point, quaternion):
    x, y, z, w = quaternion
    q, p = np.asarray([x, y, z], dtype=float), np.asarray(point, dtype=float)
    return p + 2 * np.cross(q, np.cross(q, p) + w * p)


def _geometry(item):
    points = np.asarray(item['mesh'].vertices, dtype=float)
    if item.get('rotation') is not None:
        points = np.asarray([_rotate(point, item['rotation']) for point in points])
    return points + np.asarray(item['position'], dtype=float)


def _material_name(metadata):
    if isinstance(metadata, str):
        return metadata
    if isinstance(metadata, dict):
        for key in ('material', 'name', 'preset', 'acoustic_material'):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def extract_room(recipe, material_lookup, surface_materials=None):
    """Extract inner dimensions and material entries for a single room.

    `surface_materials` maps stable surface IDs to names or metadata objects;
    `material_lookup` maps names to caller-owned material entries. Missing or
    ambiguous mappings are reported in `issues`.
    """
    require(isinstance(recipe, dict) and isinstance(material_lookup, dict),
            'A recipe and material lookup object are required.', 'ACOUSTIC_ROOM_INPUT')
    params = recipe.get('parameters')
    require(recipe.get('generator') == 'rooms' and isinstance(params, dict),
            'Acoustic extraction supports the rooms recipe only.', 'ACOUSTIC_ROOM_KIND')
    require(params.get('rooms', 2) == 1 and params.get('windows', True) is False
            and params.get('external_door', False) is False,
            'Acoustic extraction requires one room without windows or external doors.',
            'ACOUSTIC_ROOM_OPENING')
    generated = plan(recipe)
    suffixes = ('floor-0', 'ceiling-0', 'outer-0--1', 'outer-0-1',
                'partition-0', 'partition-1')
    require(len(generated) == len(suffixes) and
            all(item['id'].endswith('-' + suffix) for item, suffix in zip(generated, suffixes)),
            'Room geometry is not a single six-plane enclosure.', 'ACOUSTIC_ROOM_GEOMETRY')
    surfaces, planes = {}, {}
    for item in generated:
        # Node IDs include the recipe ID; use the generator's stable suffixes.
        stable = next(suffix for suffix in suffixes if item['id'].endswith('-' + suffix))
        points = _geometry(item)
        lo, hi = points.min(axis=0), points.max(axis=0)
        if stable == 'floor-0':
            surface_id, axis, coordinate = 'floor', 'y', float(hi[1])
        elif stable == 'ceiling-0':
            surface_id, axis, coordinate = 'ceiling', 'y', float(lo[1])
        else:
            center = (lo + hi) / 2
            if hi[0] - lo[0] < hi[2] - lo[2]:
                surface_id, axis = ('wall-x-negative' if center[0] < 0 else 'wall-x-positive'), 'x'
            else:
                surface_id, axis = ('wall-z-negative' if center[2] < 0 else 'wall-z-positive'), 'z'
            if axis == 'x':
                coordinate = float(hi[0] if center[0] < 0 else lo[0])
            else:
                coordinate = float(hi[2] if center[2] < 0 else lo[2])
        require(surface_id not in surfaces, 'Room has duplicate enclosure planes.', 'ACOUSTIC_ROOM_GEOMETRY')
        surfaces[surface_id] = dict(axis=axis, coordinate=coordinate,
                                    bounds=dict(minimum=lo.tolist(), maximum=hi.tolist()))
        planes[surface_id] = coordinate
    require(set(surfaces) == set(_SURFACES), 'Room is missing enclosure planes.', 'ACOUSTIC_ROOM_GEOMETRY')
    width = planes['wall-x-positive'] - planes['wall-x-negative']
    depth = planes['wall-z-positive'] - planes['wall-z-negative']
    height = planes['ceiling'] - planes['floor']
    require(all(math.isfinite(v) and v > 0 for v in (width, depth, height)),
            'Room interior dimensions are invalid.', 'ACOUSTIC_ROOM_GEOMETRY')

    assignments, issues = {}, []
    metadata = {} if surface_materials is None else surface_materials
    require(isinstance(metadata, dict), 'Surface material metadata must be an object.', 'ACOUSTIC_ROOM_MATERIAL')
    for surface_id in _SURFACES:
        name = _material_name(metadata.get(surface_id))
        matches = []
        for key, value in material_lookup.items():
            if isinstance(key, str) and name is not None and key.casefold() == name.casefold():
                matches.extend(value if isinstance(value, (list, tuple)) else [value])
        if name is None:
            assignments[surface_id] = None
            issues.append(dict(surface=surface_id, status='missing'))
        elif not matches:
            assignments[surface_id] = None
            issues.append(dict(surface=surface_id, status='missing', material=name))
        elif len(matches) > 1:
            assignments[surface_id] = None
            issues.append(dict(surface=surface_id, status='ambiguous', material=name))
        else:
            assignments[surface_id] = matches[0]
    return dict(dimensions=dict(width=width, depth=depth, height=height), planes=planes,
                surfaces=assignments, issues=issues)
