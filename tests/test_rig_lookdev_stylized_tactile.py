"""Offline wiring and optional Blender smoke checks for tactile shaders."""
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import lookdev_stylized_nodes as stylized


class Socket:
    def __init__(self, name):
        self.name = name
        self.default_value = None


class SocketList(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            for socket in self:
                if socket.name == key:
                    return socket
            raise KeyError(key)
        return super().__getitem__(key)


class Node:
    _wave_enums = {
        'wave_type': {'BANDS', 'RINGS'},
        'bands_direction': {'X', 'Y', 'Z', 'DIAGONAL'},
        'rings_direction': {'X', 'Y', 'Z', 'SPHERICAL'},
    }

    def __setattr__(self, name, value):
        if (getattr(self, 'bl_idname', None) == 'ShaderNodeTexWave'
                and name in self._wave_enums and value not in self._wave_enums[name]):
            raise ValueError(f'invalid {name}: {value}')
        super().__setattr__(name, value)

    def __init__(self, kind):
        self.bl_idname = kind
        self.inputs = SocketList(Socket(name) for name in (
            'Base Color', 'Alpha', 'Roughness', 'Subsurface Weight', 'Sheen Weight',
            'Normal', 'Height', 'Strength', 'Distance', 'Scale', 'Detail',
            'Distortion', 'Vector', 'Fac', 'Color', 'Color1', 'Color2',
            'IOR', 'Coat Weight', 'Coat Roughness', 'Bump', 'From Min', 'To Min',
            'Surface', 'Blend', 'Sheen Roughness',
        ))
        self.outputs = SocketList(Socket(name) for name in (
            'BSDF', 'Shader', 'Color', 'Fac', 'Normal', 'Generated', 'Object',
            'Facing', 'Value', 'Vector', 'Height',
        ))
        self.operation = None
        self.blend_type = None
        self.data_type = None
        element = lambda: type('Element', (), {'position': 0.0, 'color': None})()
        self.color_ramp = type('Ramp', (), {'elements': [element(), element()]})()


class Nodes(list):
    def new(self, kind):
        node = Node(kind)
        self.append(node)
        return node

    def clear(self):
        super().clear()


class Links(list):
    def new(self, source, target):
        self.append((source, target))


class Material:
    def __init__(self):
        self.use_nodes = True
        self.node_tree = type('Tree', (), {'nodes': Nodes(), 'links': Links()})()


class StylizedGraphTests(unittest.TestCase):
    def test_each_preset_builds_expected_wired_graph(self):
        expected = {
            'polymer_clay': {'ShaderNodeTexNoise', 'ShaderNodeBump', 'ShaderNodeBsdfPrincipled'},
            'plush_velvet': {'ShaderNodeLayerWeight', 'ShaderNodeTexWave', 'ShaderNodeBump', 'ShaderNodeBsdfPrincipled'},
            'wooden_toy': {'ShaderNodeTexWave', 'ShaderNodeTexNoise', 'ShaderNodeBump', 'ShaderNodeBsdfPrincipled'},
        }
        methods = {
            'polymer_clay': stylized.build_polymer_clay,
            'plush_velvet': stylized.build_plush_velvet,
            'wooden_toy': stylized.build_wooden_toy,
        }
        for preset, build in methods.items():
            with self.subTest(preset=preset):
                material = Material()
                result = build(material, {'roughness': 0.42, 'scale': 12})
                self.assertIs(result, material)
                kinds = {node.bl_idname for node in material.node_tree.nodes}
                self.assertTrue(expected[preset] <= kinds)
                self.assertGreaterEqual(len(material.node_tree.links), 4)
                principled = next(n for n in material.node_tree.nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled')
                self.assertEqual(principled.inputs['Roughness'].default_value, 0.42)
                textures = [n for n in material.node_tree.nodes
                            if n.bl_idname in ('ShaderNodeTexNoise', 'ShaderNodeTexWave')]
                for texture in textures:
                    sources = [a for a, b in material.node_tree.links
                               if b is texture.inputs['Vector']]
                    self.assertEqual(len(sources), 1)
                    self.assertTrue(any(sources[0] is n.outputs['Object']
                                        for n in material.node_tree.nodes
                                        if n.bl_idname == 'ShaderNodeTexCoord'))
                if preset == 'wooden_toy':
                    wave = next(n for n in textures if n.bl_idname == 'ShaderNodeTexWave')
                    self.assertEqual((wave.wave_type, wave.rings_direction), ('RINGS', 'Z'))

    def test_each_preset_uses_normalized_base_color_alpha(self):
        for build in (stylized.build_polymer_clay, stylized.build_plush_velvet,
                      stylized.build_wooden_toy):
            for alpha, expected in ((0.0, 0.0), (0.25, 0.25), (1.5, 1.0)):
                with self.subTest(preset=build.__name__, alpha=alpha):
                    material = Material()
                    build(material, {'base_color': [1.0, 0.3, 0.6, alpha]})
                    shader = next(n for n in material.node_tree.nodes
                                  if n.bl_idname == 'ShaderNodeBsdfPrincipled')
                    socket = shader.inputs['Alpha']
                    self.assertEqual(socket.default_value, expected)
                    self.assertFalse(any(target is socket for _, target in material.node_tree.links))

    def test_edge_masks_put_configured_tint_at_grazing_angle(self):
        for build, setting in ((stylized.build_plush_velvet, 'edge_brightening'),
                               (stylized.build_wooden_toy, 'edge_wear')):
            for strength in (0.0, 0.37, 1.0):
                with self.subTest(preset=build.__name__, strength=strength):
                    material = Material()
                    build(material, {setting: strength})
                    ramp = next(n for n in material.node_tree.nodes
                                if n.bl_idname == 'ShaderNodeValToRGB')
                    low, high = ramp.color_ramp.elements
                    self.assertEqual((low.position, low.color), (0.0, (0.0, 0.0, 0.0, 1.0)))
                    self.assertEqual((high.position, high.color), (1.0, (strength,) * 3 + (1.0,)))
                    layer = next(n for n in material.node_tree.nodes
                                 if n.bl_idname == 'ShaderNodeLayerWeight')
                    self.assertIn((layer.outputs['Facing'], ramp.inputs['Fac']), material.node_tree.links)

    def test_wave_mock_rejects_invalid_enums(self):
        wave = Node('ShaderNodeTexWave')
        for field, value in (('wave_type', 'Z'), ('bands_direction', 'RINGS'),
                             ('rings_direction', 'DIAGONAL')):
            with self.subTest(field=field), self.assertRaises(ValueError):
                setattr(wave, field, value)

    def test_invalid_preset_settings_fail_before_material_mutation(self):
        material = Material()
        with self.assertRaises(ValueError):
            stylized.build_wooden_toy(material, {'scale': 0})
        self.assertEqual(material.node_tree.nodes, [])

    def test_import_does_not_require_bpy(self):
        with mock.patch.dict(sys.modules, {'bpy': None}):
            self.assertEqual(stylized.normalize_settings('polymer_clay')['scale'], 80.0)


@unittest.skipUnless(os.environ.get('HATCH_LOOKDEV_BLENDER_TEST') == '1',
                     'Enable HATCH_LOOKDEV_BLENDER_TEST=1 for the Blender sphere smoke test.')
class BlenderSphereSmokeTests(unittest.TestCase):
    def test_all_tactile_materials_build_and_render_on_sphere(self):
        import subprocess
        import tempfile
        blender = os.environ.get('HATCH_BLENDER')
        self.assertTrue(blender and Path(blender).is_file())
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='stylized-tactile-') as directory:
            script = Path(directory) / 'smoke.py'
            script.write_text('''\nimport bpy, sys\nsys.path.insert(0, sys.argv[-1])\nimport lookdev_stylized_nodes as s\nscene=bpy.context.scene\nbpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete(use_global=False)\nscene.render.film_transparent=True\nscene.render.engine="BLENDER_EEVEE_NEXT"\nscene.render.resolution_x=64; scene.render.resolution_y=64; scene.render.resolution_percentage=100\nbpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12)\nobj=bpy.context.object\nobj.rotation_euler[0]=0.25\nbpy.ops.object.shade_smooth()\nbpy.ops.object.camera_add(location=(0,-3.2,0.2))\nscene.camera=bpy.context.object\nscene.camera.rotation_euler=(1.52,0,0)\nbpy.ops.object.light_add(type="AREA", location=(-2,-2,2))\nbpy.context.object.data.energy=450\nbpy.context.object.data.shape="DISK"\nbpy.context.object.data.size=4\nimport os, tempfile\nassert {o.type for o in scene.objects} == {"MESH", "CAMERA", "LIGHT"}\nassert sum(o.type == "MESH" for o in scene.objects) == 1\nsphere_samples=[]\nfor name, build in (("clay", s.build_polymer_clay), ("velvet", s.build_plush_velvet), ("wood", s.build_wooden_toy)):\n    m=bpy.data.materials.new(name); build(m); obj.data.materials.clear(); obj.data.materials.append(m)\n    with tempfile.TemporaryDirectory() as d:\n        scene.render.filepath=os.path.join(d, "sphere.png"); bpy.ops.render.render(write_still=True)\n        image=bpy.data.images.load(scene.render.filepath); pixels=list(image.pixels); bpy.data.images.remove(image)\n    center=(32*64+32)*4\n    assert pixels[center+3] > 0.99 and pixels[3] < 0.01, name\n    sphere_samples.append(pixels)\nfor i in range(len(sphere_samples)):\n    for j in range(i):\n        differences=[abs(sphere_samples[i][k]-sphere_samples[j][k]) for k in range(0, len(pixels), 4) if sphere_samples[i][k+3] > 0.99]\n        assert sum(differences)/len(differences) > 0.005, (i, j)\n# Compare the same local-space region on differently sized meshes.\nbpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete(use_global=False)\nbpy.ops.object.camera_add(location=(0,0,5)); camera=bpy.context.object\ncamera.data.type="ORTHO"; camera.data.ortho_scale=1; scene.camera=camera\nscene.render.resolution_x=32; scene.render.resolution_y=32\nscene.view_settings.view_transform="Standard"\nimport os, tempfile\nfor build in (s.build_polymer_clay, s.build_plush_velvet, s.build_wooden_toy):\n    material=bpy.data.materials.new("coordinate test"); build(material, {"scale": 3})\n    tree=material.node_tree\n    textures=[n for n in tree.nodes if n.bl_idname in ("ShaderNodeTexNoise", "ShaderNodeTexWave")]\n    output=next(n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial")\n    emission=tree.nodes.new("ShaderNodeEmission"); tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])\n    for texture in textures:\n        tree.links.new(texture.outputs["Color"], emission.inputs["Color"])\n        samples=[]\n        for size in (2, 4):\n            bpy.ops.mesh.primitive_plane_add(size=size); plane=bpy.context.object\n            plane.data.materials.append(material)\n            with tempfile.TemporaryDirectory() as d:\n                scene.render.filepath=os.path.join(d, "sample.png"); bpy.ops.render.render(write_still=True)\n                image=bpy.data.images.load(scene.render.filepath); samples.append(list(image.pixels)); bpy.data.images.remove(image)\n            bpy.data.objects.remove(plane, do_unlink=True)\n        assert max(abs(a-b) for a,b in zip(*samples)) < 0.01, (build.__name__, texture.name)\n        assert max(samples[0])-min(samples[0]) > 0.05\n''')
            result = subprocess.run([blender, '--background', '--factory-startup', '--disable-autoexec',
                                     '--threads', '1', '--python-exit-code', '1', '--python', str(script),
                                     '--', str(root / 'scripts')], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout[-5000:])


if __name__ == '__main__':
    unittest.main()
