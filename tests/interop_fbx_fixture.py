"""Blender-only: write the FBX fixtures used by the live test into ./fbx, with its image in ./media."""
from pathlib import Path

import bpy


def character():
    """A two-bone arm: skinned, textured, morphing, animated twice, plus data GLB import drops."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 24
    rings = 4
    points = [(x, y, z * .5) for z in range(rings) for x, y in ((-.2, -.2), (.2, -.2), (.2, .2), (-.2, .2))]
    faces = [(0, 3, 2, 1), tuple(range(4 * rings - 4, 4 * rings))]
    faces += [(4 * z + a, 4 * z + (a + 1) % 4, 4 * z + 4 + (a + 1) % 4, 4 * z + 4 + a)
              for z in range(rings - 1) for a in range(4)]
    mesh = bpy.data.meshes.new('Arm')
    mesh.from_pydata(points, [], faces)
    for name in ('UVMap', 'Lightmap', 'Third'):
        mesh.uv_layers.new(name=name)
    arm = bpy.data.objects.new('Arm', mesh)
    scene.collection.objects.link(arm)
    arm['studio_note'] = 'kept only in the source'
    arm.shape_key_add(name='Basis')
    key = arm.shape_key_add(name='Bulge')
    for index in range(4, 8):
        key.data[index].co.x *= 2

    image = bpy.data.images.new('Checker', 4, 4)
    image.pixels = [value for i in range(16) for value in ((1, 0, 0, 1) if (i + i // 4) % 2 else (0, 0, 1, 1))]
    image.filepath_raw = str(Path('media/checker.png').absolute())
    image.file_format = 'PNG'
    image.save()
    material = bpy.data.materials.new('Skin')
    material.use_nodes = True
    texture = material.node_tree.nodes.new('ShaderNodeTexImage')
    texture.image = image
    material.node_tree.links.new(material.node_tree.nodes['Principled BSDF'].inputs['Base Color'],
                                 texture.outputs['Color'])
    mesh.materials.append(material)

    armature = bpy.data.objects.new('Rig', bpy.data.armatures.new('Rig'))
    scene.collection.objects.link(armature)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode='EDIT')
    upper = armature.data.edit_bones.new('Upper')
    upper.head, upper.tail = (0, 0, 0), (0, 0, .75)
    lower = armature.data.edit_bones.new('Lower')
    lower.head, lower.tail, lower.parent = (0, 0, .75), (0, 0, 1.5), upper
    bpy.ops.object.mode_set(mode='OBJECT')
    for name, chosen in (('Upper', range(0, 8)), ('Lower', range(8, 16))):
        arm.vertex_groups.new(name=name).add(list(chosen), 1., 'REPLACE')
    arm.parent = armature
    arm.modifiers.new('Armature', 'ARMATURE').object = armature
    bone = armature.pose.bones['Lower']
    bone.rotation_mode = 'XYZ'
    armature.animation_data_create()
    for name, angle, end in (('Bend', 1., 12), ('Twist', -.5, 36)):
        action = bpy.data.actions.new(name)
        armature.animation_data.action = action
        for frame, value in ((0, 0.), (end, angle)):
            bone.rotation_euler = (value, 0, 0)
            bone.keyframe_insert('rotation_euler', frame=frame)
        armature.animation_data.action = None
        track = armature.animation_data.nla_tracks.new()
        track.name = name
        strip = track.strips.new(name, 0, action)
        strip.action_slot = action.slots[0]
        strip.name = name
        bone.rotation_euler = (0, 0, 0)
    camera = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    light = bpy.data.objects.new('Lamp', bpy.data.lights.new('Lamp', 'POINT'))
    scene.collection.objects.link(camera)
    scene.collection.objects.link(light)
    scene.frame_end = 36


def main():
    for name in ('fbx', 'media'):
        Path(name).mkdir()
    character()
    shared = dict(use_custom_props=True, add_leaf_bones=False, bake_anim_use_all_actions=False,
                  bake_anim_use_nla_strips=True, bake_anim_simplify_factor=0.)
    bpy.ops.export_scene.fbx(filepath=str(Path('fbx/embedded.fbx').absolute()), path_mode='COPY',
                             embed_textures=True, **shared)
    bpy.ops.export_scene.fbx(filepath=str(Path('fbx/external.fbx').absolute()), path_mode='RELATIVE',
                             embed_textures=False, **shared)


if __name__ == '__main__':
    main()
