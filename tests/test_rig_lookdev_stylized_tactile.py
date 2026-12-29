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
    def __init__(self, kind):
        self.bl_idname = kind
        self.inputs = SocketList(Socket(name) for name in (
            'Base Color', 'Roughness', 'Subsurface Weight', 'Sheen Weight',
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
                self.assertTrue(any(a.name == 'Generated' for node in material.node_tree.nodes
                                    for a, _ in material.node_tree.links if a.name == 'Generated'))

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
            script.write_text('''\nimport bpy, sys\nsys.path.insert(0, sys.argv[-1])\nimport lookdev_stylized_nodes as s\nscene=bpy.context.scene\nscene.render.engine="BLENDER_EEVEE_NEXT"\nscene.render.resolution_x=64; scene.render.resolution_y=64; scene.render.resolution_percentage=100\nbpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12)\nobj=bpy.context.object\nobj.rotation_euler[0]=0.25\nbpy.ops.object.shade_smooth()\nbpy.ops.object.camera_add(location=(0,-3.2,0.2))\nscene.camera=bpy.context.object\nscene.camera.rotation_euler=(1.52,0,0)\nbpy.ops.object.light_add(type="AREA", location=(-2,-2,2))\nbpy.context.object.data.energy=450\nbpy.context.object.data.shape="DISK"\nbpy.context.object.data.size=4\nfor name, build in (("clay", s.build_polymer_clay), ("velvet", s.build_plush_velvet), ("wood", s.build_wooden_toy)):\n    m=bpy.data.materials.new(name); build(m); obj.data.materials.clear(); obj.data.materials.append(m)\n    bpy.ops.render.render()\n''')
            result = subprocess.run([blender, '--background', '--factory-startup', '--disable-autoexec',
                                     '--threads', '1', '--python-exit-code', '1', '--python', str(script),
                                     '--', str(root / 'scripts')], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout[-5000:])


if __name__ == '__main__':
    unittest.main()
