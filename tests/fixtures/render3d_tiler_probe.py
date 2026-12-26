"""Fixed trusted fixture used by test_render3d_tiler; runs inside Blender 4.5."""
import json
from pathlib import Path
import sys

import bpy

job = json.loads(Path(sys.argv[sys.argv.index('--') + 1]).read_text(encoding='utf-8'))
sys.path.insert(0, job['scripts'])
from render3d_tiler import apply_tile

bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
scene = bpy.context.scene
for x in (-1.2, 0, 1.2):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(x, 0, 0))
    material = bpy.data.materials.new('probe')
    material.use_nodes = True
    material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.5 + x / 3, 0.4, 0.5 - x / 3, 1)
    bpy.context.object.data.materials.append(material)
bpy.ops.object.light_add(type='AREA', location=(2, -3, 4))
bpy.context.object.data.energy = 300
bpy.ops.object.camera_add(location=(0, -6, 0), rotation=(1.5707963, 0, 0))
scene.camera = bpy.context.object
for name, plan in job['plans'].items():
    for tile in plan['tiles']:
        apply_tile(scene, plan, tile['index'])
        scene.render.filepath = str(Path(job['destination']) / name / Path(tile['path']).name)
        bpy.ops.render.render(write_still=True)
