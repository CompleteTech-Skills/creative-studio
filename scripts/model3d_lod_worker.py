"""Fixed Blender worker for model3d_lod.py: decimate each mesh of one .npz file."""
import sys

import bpy
import numpy as np


def main(source, destination):
    result = {'version': np.array(bpy.app.version_string)}
    with np.load(source, allow_pickle=False) as arrays:
        for index in range(int(arrays['count'])):
            mesh = bpy.data.meshes.new('lod')
            mesh.from_pydata(arrays[f'{index}.points'], [], arrays[f'{index}.faces'].tolist())
            for name in ('TEXCOORD_0', 'TEXCOORD_1'):
                if f'{index}.{name}' in arrays:
                    layer = mesh.uv_layers.new(name=name, do_init=False)
                    layer.uv.foreach_set('vector', arrays[f'{index}.{name}'].astype(np.float32).reshape(-1))
            if f'{index}.COLOR_0' in arrays:
                color = mesh.color_attributes.new('COLOR_0', 'FLOAT_COLOR', 'CORNER')
                color.data.foreach_set('color', arrays[f'{index}.COLOR_0'].astype(np.float32).reshape(-1))
            item = bpy.data.objects.new('lod', mesh)
            bpy.context.scene.collection.objects.link(item)
            modifier = item.modifiers.new('lod', 'DECIMATE')
            modifier.decimate_type = 'COLLAPSE'
            modifier.ratio = float(arrays[f'{index}.ratio'])
            modifier.use_collapse_triangulate = True
            reduced = item.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
            points = np.empty(len(reduced.vertices) * 3, dtype=np.float32)
            reduced.vertices.foreach_get('co', points)
            faces = np.empty(len(reduced.loops), dtype=np.int32)
            reduced.loops.foreach_get('vertex_index', faces)
            if len(faces) != 3 * len(reduced.polygons):
                raise RuntimeError('Decimate returned a polygon that is not a triangle.')
            result[f'{index}.points'] = points.reshape(-1, 3).astype(np.float64)
            result[f'{index}.faces'] = faces.reshape(-1, 3).astype(np.int64)
            for name in ('TEXCOORD_0', 'TEXCOORD_1'):
                if f'{index}.{name}' in arrays:
                    values = np.empty(len(faces) * 2, dtype=np.float32)
                    reduced.uv_layers[name].uv.foreach_get('vector', values)
                    result[f'{index}.{name}'] = values.reshape(-1, 2).astype(np.float64)
            if f'{index}.COLOR_0' in arrays:
                values = np.empty(len(faces) * 4, dtype=np.float32)
                reduced.color_attributes['COLOR_0'].data.foreach_get('color', values)
                result[f'{index}.COLOR_0'] = np.clip(values.reshape(-1, 4), 0, 1).astype(np.float64)
    np.savez(destination, **result)


if __name__ == '__main__':
    main(*sys.argv[sys.argv.index('--') + 1:])
