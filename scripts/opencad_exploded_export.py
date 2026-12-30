"""Export static and animated exploded assemblies as glTF binary files."""
from pathlib import Path
import numpy as np
from opencad_exploded import explode
from rig_gltf import GltfBuilder


def _mesh_data(mesh):
    if isinstance(mesh, dict):
        positions, triangles = mesh.get('positions'), mesh.get('triangles')
    else:
        positions, triangles = getattr(mesh, 'positions', None), getattr(mesh, 'triangles', None)
    positions = np.asarray(positions, dtype=float)
    triangles = np.asarray(triangles)
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions) or not np.isfinite(positions).all():
        raise ValueError('leaf positions must be finite world-space VEC3 values')
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles)
            or not np.issubdtype(triangles.dtype, np.integer)
            or np.any(triangles < 0) or np.any(triangles >= len(positions))):
        raise ValueError('leaf triangles must contain valid indexed triangles')
    return positions, triangles.astype(np.uint32)


def export_exploded(parts, static_path, animated_path, *, samples=33):
    """Write full static explosion and sampled assembled/exploded/return animation.

    Parts are dictionaries with unique ``id`` values and optional ``parent``
    and ``axis``. Leaf parts have ``mesh`` (Mesh-like or mapping with
    ``positions`` and ``triangles``); positions are world-space. Internal
    nodes can provide ``bounds``.
    """
    if type(samples) is not int or samples < 3 or samples % 2 == 0:
        raise ValueError('samples must be an odd integer of at least three')
    parts = list(parts)
    static_path, animated_path = Path(static_path), Path(animated_path)
    if static_path.resolve() == animated_path.resolve():
        raise ValueError('static and animated outputs must be different files')
    if static_path.exists() or animated_path.exists():
        raise FileExistsError('exploded output already exists')
    nodes, meshes = [], {}
    for item in parts:
        row = {key: item[key] for key in ('id', 'parent', 'axis', 'bounds') if key in item}
        if 'mesh' in item:
            pos, tri = _mesh_data(item['mesh'])
            row['bounds'] = [pos.min(axis=0).tolist(), pos.max(axis=0).tolist()]
            meshes[item['id']] = (pos, tri)
        elif 'bounds' not in row:
            raise ValueError(f"part {item.get('id')} needs mesh geometry or bounds")
        nodes.append(row)
    result = explode(nodes)
    if result['unresolved']:
        raise ValueError('full explosion has unresolved leaf overlaps')

    for animated, path in ((False, static_path), (True, animated_path)):
        builder, mesh_nodes = GltfBuilder(), {}
        for item in parts:
            ident = item['id']
            if ident not in meshes:
                continue
            positions, triangles = meshes[ident]
            builder.json['meshes'].append({'name': ident, 'primitives': [{
                'attributes': {'POSITION': builder.accessor(positions, 'VEC3', target=34962, bounds=True)},
                'indices': builder.accessor(triangles.reshape(-1), 'SCALAR', 5125, target=34963), 'mode': 4}]})
            index = len(builder.json['nodes'])
            builder.json['nodes'].append({'name': ident, 'mesh': len(builder.json['meshes']) - 1,
                                          'translation': list(result['offsets'][ident]) if not animated else [0., 0., 0.]})
            mesh_nodes[ident] = index
        builder.json['scenes'] = [{'nodes': list(mesh_nodes.values())}]
        if animated:
            times = np.linspace(0., 2., samples)
            phase = np.where(times <= 1., times, 2. - times)
            factors = phase**2 * (3. - 2. * phase)
            animation = {'name': 'exploded-and-return', 'samplers': [], 'channels': []}
            for ident, index in mesh_nodes.items():
                offset = np.asarray(result['offsets'][ident], dtype=float)
                values = np.asarray([offset * factor for factor in factors])
                animation['samplers'].append({'input': builder.accessor(times, 'SCALAR', bounds=True),
                    'output': builder.accessor(values, 'VEC3'), 'interpolation': 'LINEAR'})
                animation['channels'].append({'sampler': len(animation['samplers']) - 1,
                    'target': {'node': index, 'path': 'translation'}})
            builder.json['animations'] = [animation]
        builder.write(path)
    return {'static_path': str(static_path), 'animated_path': str(animated_path),
            'offsets': result['offsets'], 'leaders': result['leaders']}
