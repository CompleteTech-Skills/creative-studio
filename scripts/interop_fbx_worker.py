"""Fixed Blender-only worker: one private FBX in, one GLB and one measured report out.

Blender's own FBX add-on parses and imports the file. This worker adds three things the
add-on does not do: it never opens a file named inside the FBX, it checks the caller's
ceilings before building geometry, and it counts what the source holds so that the caller
can say what was lost.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import bpy

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rig_errors import RigError, require, slug  # noqa: E402  (standard library only)

# Containers and links whose content is counted under another feature. Textures are
# counted as images after import, because one picture spans several records.
STRUCTURAL = {'Geometry:Shape', 'Deformer:Cluster', 'Deformer:BlendShape', 'Pose:BindPose',
              'AnimationCurve:', 'AnimationLayer:', 'AnimationCurveNode:',
              *('NodeAttribute:' + kind for kind in ('Null', 'LimbNode', 'Limb', 'Root', 'Mesh'))}
FEATURES = {'Geometry:Mesh': 'mesh', 'Model:LimbNode': 'skeleton.bone', 'Model:Limb': 'skeleton.bone',
            'Deformer:Skin': 'skin', 'Deformer:BlendShapeChannel': 'morph', 'AnimationStack:': 'animation.clip',
            'NodeAttribute:Camera': 'camera', 'NodeAttribute:Light': 'light'}
FAMILIES = {'Model': 'scene.node', 'Material': 'material', 'Constraint': 'constraint'}
IMAGES = ('Texture', 'Video')
HANDLED_LAYERS = {b'LayerElementNormal', b'LayerElementUV', b'LayerElementColor', b'LayerElementMaterial',
                  b'LayerElementSmoothing'}
ANIMATED = {b'Lcl Translation', b'Lcl Rotation', b'Lcl Scaling', b'DeformPercent'}
MAX_KINDS = 64


def _text(value):
    return value.decode('utf-8', 'replace') if isinstance(value, bytes) else ''


def _child(element, name):
    return next((child for child in element.elems if child.id == name), None)


def _length(element, name):
    child = _child(element, name)
    values = child.props[0] if child is not None and child.props else ()
    return len(values) if hasattr(values, '__len__') else 0


def inventory(root, limits):
    """Count every object in the file and enforce ceilings while it is still plain arrays."""
    counts, vertices, triangles = Counter(), 0, 0
    objects = _child(root, b'Objects')
    require(objects is not None, 'INTEROP_FBX_CONTENT', 'The FBX file has no Objects section.')
    kinds = {}
    for element in objects.elems:
        require(len(element.props) >= 3 and all(isinstance(value, bytes) for value in element.props[1:3]),
                'INTEROP_FBX_CONTENT', 'An FBX object record is malformed.')
        kind = _text(element.id) + ':' + _text(element.props[2])
        kinds[element.props[0]] = kind
        family = FAMILIES.get(kind.split(':', 1)[0])
        if kind in FEATURES:
            counts[FEATURES[kind]] += 1
        elif family:
            counts[family] += 1
        elif kind not in STRUCTURAL and not kind.startswith(IMAGES):
            name = 'fbx.' + slug(kind.replace(':', '.'))
            counts[name if name in counts or len(counts) < MAX_KINDS else 'fbx.other'] += 1
        properties = _child(element, b'Properties70')
        for item in properties.elems if properties is not None else ():
            if len(item.props) > 3 and isinstance(item.props[3], bytes) and b'U' in item.props[3]:
                counts['custom-property'] += 1
        if kind == 'Geometry:Mesh':
            corners, faces = _length(element, b'PolygonVertexIndex'), 0
            indices = _child(element, b'PolygonVertexIndex')
            if corners:
                faces = sum(index < 0 for index in indices.props[0])
            vertices += _length(element, b'Vertices') // 3
            triangles += max(0, corners - 2 * faces)
            require(vertices <= limits['vertices'], 'RIG_LIMIT_VERTICES', 'FBX exceeds its vertex budget.',
                    expected=limits['vertices'], observed=vertices)
            require(triangles <= limits['triangles'], 'RIG_LIMIT_TRIANGLES', 'FBX exceeds its triangle budget.',
                    expected=limits['triangles'], observed=triangles)
            for layer in element.elems:
                if layer.id.startswith(b'LayerElement') and layer.id not in HANDLED_LAYERS:
                    name = 'mesh.layer-' + slug(_text(layer.id)[len('LayerElement'):])
                    counts[name if name in counts or len(counts) < MAX_KINDS else 'fbx.other'] += 1
        if kind == 'Deformer:Skin':
            method = _child(element, b'SkinningType')
            if method is not None and method.props and method.props[0] not in (b'Linear', b'Rigid'):
                counts['skin.nonlinear'] += 1
    for name, code in (('skeleton.bone', 'BONES'), ('morph', 'MORPHS'), ('animation.clip', 'CLIPS')):
        key = code.lower()
        require(counts[name] <= limits[key], 'RIG_LIMIT_' + code, f'FBX exceeds its {key} budget.',
                expected=limits[key], observed=counts[name])
    shapes = Counter()
    connections = _child(root, b'Connections')
    for link in connections.elems if connections is not None else ():
        if len(link.props) < 3:
            continue
        source, target = kinds.get(link.props[1]), kinds.get(link.props[2])
        if link.props[0] == b'OO' and source == 'Geometry:Shape' and target == 'Deformer:BlendShapeChannel':
            shapes[link.props[2]] += 1
            require(shapes[link.props[2]] == 1, 'INTEROP_FBX_INBETWEEN',
                    'Blender cannot import in-between blend shapes.',
                    correction='Bake each in-between target to its own blend shape and export again.')
        if (link.props[0] == b'OP' and source == 'AnimationCurveNode:' and len(link.props) > 3
                and target is not None and link.props[3] not in ANIMATED):
            counts['animation.property'] += 1
    return dict(counts)


def without_file_access(filepath, dirname='', **_):
    """Stand in for the add-on's image loader, which would open paths chosen by the FBX."""
    image = bpy.data.images.new(os.path.basename(str(filepath))[:48] or 'texture', 1, 1)
    image.source = 'FILE'
    image.filepath = ''
    return image


def split_stacks(module, clips, losses):
    """Import the base layer of each animation stack onto its own named track."""
    original = module.blen_read_animations

    def owners():
        yield from bpy.data.objects
        yield from bpy.data.shape_keys

    def replacement(stack_template, layer_template, stacks, *rest):
        for identifier, (item, layers) in stacks.items():
            losses['animation.layer'] += max(0, len(layers) - 1)
            for layer in list(layers.items())[:1]:
                # The importer skips the object motion of meshes parented to an armature.
                for target in layer[1][1]:
                    owner = getattr(target, 'bl_obj', None)
                    if owner is not None and owner.type == 'MESH' and owner.parent and owner.parent.type == 'ARMATURE':
                        losses['animation.skinned-mesh'] += 1
                original(stack_template, layer_template, {identifier: (item, dict([layer]))}, *rest)
            base = slug(_text(item[0].props[1]).split('\x00', 1)[0])[:40]
            name, number = base, 2
            while name in clips:
                name, number = f'{base}-{number}', number + 1
            used = False
            for owner in owners():
                data = owner.animation_data
                action = data.action if data else None
                if action is None:
                    continue
                data.action = None
                if not any(curve.keyframe_points for curve in action.fcurves):
                    continue
                track = data.nla_tracks.new()
                track.name = name
                start, end = action.frame_range
                strip = track.strips.new(name, math.floor(start), action)
                strip.action_slot = action.slots[0]
                strip.frame_start, strip.frame_end = start, max(end, start + 1e-3)
                strip.action_frame_start, strip.action_frame_end = start, max(end, start + 1e-3)
                used = True
            if used:
                clips.append(name)

    module.blen_read_animations = replacement


def limit_scene(limits, losses):
    """Remove data the canonical GLB cannot hold, counting each removal, then recheck the budget."""
    scene = bpy.context.scene
    frames = [value for owner in (*bpy.data.objects, *bpy.data.shape_keys) if owner.animation_data
              for track in owner.animation_data.nla_tracks for strip in track.strips
              for value in (strip.frame_start, strip.frame_end)]
    seconds = (max(frames) - min(0, min(frames))) * scene.render.fps_base / scene.render.fps if frames else 0
    require(math.isfinite(seconds) and seconds <= limits['duration'], 'RIG_LIMIT_DURATION',
            'FBX animation exceeds its duration budget.', expected=limits['duration'], observed=seconds)
    used, triangles = set(), 0
    for item in scene.objects:
        if item.type != 'MESH':
            continue
        mesh = item.data
        mesh.calc_loop_triangles()
        triangles += len(mesh.loop_triangles)
        require(triangles <= limits['triangles'], 'RIG_LIMIT_TRIANGLES', 'FBX exceeds its triangle budget.',
                expected=limits['triangles'], observed=triangles)
        if len(mesh.polygons):
            if mesh not in used:
                losses['mesh.polygon'] += sum(face.loop_total > 3 for face in mesh.polygons)
                losses['mesh.loose-edge'] += len(mesh.edges) - len({loop.edge_index for loop in mesh.loops})
                losses['mesh.uv-set'] += max(0, len(mesh.uv_layers) - 2)
                losses['mesh.color-set'] += max(0, len(mesh.color_attributes) - 1)
                while len(mesh.uv_layers) > 2:
                    mesh.uv_layers.remove(mesh.uv_layers[-1])
            used.add(mesh)
            if any(modifier.type == 'ARMATURE' for modifier in item.modifiers):
                losses['skin.influence'] += sum(sum(group.weight > 0 for group in vertex.groups) > limits['influences']
                                                for vertex in mesh.vertices)
    images = []
    for image in bpy.data.images:
        if image.packed_file:
            images.append(hashlib.sha256(image.packed_file.data).hexdigest())
        else:
            losses['texture.external'] += 1
    for image in [image for image in bpy.data.images if not image.packed_file]:
        bpy.data.images.remove(image)
    armatures = [item for item in scene.objects if item.type == 'ARMATURE']
    return dict(meshes=len(used), triangles=triangles, bones=sum(len(item.data.bones) for item in armatures),
                skins=sum(any(modifier.type == 'ARMATURE' for modifier in item.modifiers)
                          for item in scene.objects if item.type == 'MESH' and len(item.data.polygons)),
                morphs=sum(len(mesh.shape_keys.key_blocks) - 1 for mesh in used if mesh.shape_keys),
                embedded_images=images, fps=scene.render.fps / scene.render.fps_base)


def convert(limits):
    require(bpy.app.version[:2] == (4, 5), 'INTEROP_BLENDER_VERSION', 'FBX import requires Blender 4.5 LTS.',
            expected='4.5', observed=bpy.app.version_string)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    from bpy_extras import image_utils
    from io_scene_fbx import import_fbx, parse_fbx

    source = str(Path('source.fbx').absolute())
    root, version = parse_fbx.parse(source)
    counts = inventory(root, limits)
    del root
    losses, clips = Counter(), []
    image_utils.load_image = without_file_access
    split_stacks(import_fbx, clips, losses)
    bpy.ops.import_scene.fbx(filepath=source, use_image_search=False, use_custom_props=False,
                             use_subsurf=False, anim_offset=0.)
    imported = limit_scene(limits, losses)
    bpy.ops.export_scene.gltf(
        filepath=str(Path('model.glb').absolute()), export_format='GLB', export_yup=True, export_extras=False,
        export_cameras=False, export_lights=False, export_skins=True, export_all_influences=False,
        export_influence_nb=limits['influences'], export_morph=True, export_morph_animation=True,
        export_vertex_color='ACTIVE', export_all_vertex_colors=False, export_animations=bool(clips),
        export_animation_mode='NLA_TRACKS', export_frame_range=False, export_force_sampling=True)
    return dict(ok=True, fbx_version=version, blender=bpy.app.version_string,
                build=bpy.app.build_hash.decode('ascii', 'replace'), source=counts, clips=clips,
                losses={name: count for name, count in losses.items() if count}, **imported)


def main():
    limits = json.loads(Path('limits.json').read_text(encoding='utf-8'))
    try:
        result = convert(limits)
    except RigError as exc:
        result = dict(ok=False, error=exc.report)
    Path('report.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
