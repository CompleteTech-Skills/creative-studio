"""COLLADA import checked against literal coordinates and hostile documents."""
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import interop_dae
from interop_dae import import_dae, write_glb
from rig_errors import RigError
from rig_import import load_character_model
from rig_skeleton import evaluate_fk
from rig_skinning import deform_mesh

NS = 'http://www.collada.org/2005/11/COLLADASchema'
IDENTITY = '1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1'
# A 1 x 2 x 3 box in canonical axes: X across, Y up, Z forward.
BOX = np.array([[x, y, z] for x in (0, 1) for y in (0, 2) for z in (0, 3)], dtype=float)
QUADS = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]


def text(values):
    return ' '.join(repr(value) for value in np.asarray(values).ravel().tolist())


def source(name, values, params):
    values = np.asarray(values)
    return (f'<source id="{name}"><float_array id="{name}-a" count="{values.size}">{text(values)}</float_array>'
            f'<technique_common><accessor source="#{name}-a" count="{values.size // len(params)}" stride="{len(params)}">'
            + ''.join(f'<param name="{param}" type="float"/>' for param in params) + '</accessor></technique_common></source>')


def geometry(positions, primitive, *, extra='', name='g'):
    return (f'<geometry id="{name}" name="Part"><mesh>{source(name + "-p", positions, "XYZ")}{extra}'
            f'<vertices id="{name}-v"><input semantic="POSITION" source="#{name}-p"/></vertices>{primitive}</mesh></geometry>')


def polylist(faces, name='g', tag=''):
    return (f'<polylist count="{len(faces)}"{tag}><input semantic="VERTEX" source="#{name}-v" offset="0"/>'
            f'<vcount>{" ".join(str(len(face)) for face in faces)}</vcount>'
            f'<p>{" ".join(str(i) for face in faces for i in face)}</p></polylist>')


def document(geometries, nodes, *, unit='<unit meter="1"/>', axis='Y_UP', libraries='', head='', version='1.4.1', ns=NS):
    return (f'<?xml version="1.0" encoding="utf-8"?>{head}<COLLADA xmlns="{ns}" version="{version}">'
            f'<asset>{unit}<up_axis>{axis}</up_axis></asset>{libraries}<library_geometries>{geometries}</library_geometries>'
            f'<library_visual_scenes><visual_scene id="S">{nodes}</visual_scene></library_visual_scenes>'
            '<scene><instance_visual_scene url="#S"/></scene></COLLADA>')


def png(width=1, height=1, second=None):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    head = chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
    if second:head += chunk(b'IHDR', struct.pack('>IIBBBBB', *second, 8, 2, 0, 0, 0))
    raw = b''.join(b'\0' + b'\x80\x40\x20' * width for _ in range(height))
    return b'\x89PNG\r\n\x1a\n' + head + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b'')


NODE = '<node id="N"><instance_geometry url="#g"/></node>'


class DaeTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve() / 'model'
        self.root.mkdir()

    def write(self, content, name='model.dae'):
        path = self.root / name
        path.write_bytes(content if isinstance(content, bytes) else content.encode('utf-8'))
        return path

    def load(self, content, **options):
        return import_dae(self.write(content), **options)

    def refused(self, content, code, **options):
        with self.assertRaises(RigError) as caught:
            self.load(content, **options)
        self.assertEqual(caught.exception.report['code'], code, caught.exception)

    def features(self, model):
        entries = model.report['loss']['features']
        keys = [(entry['feature'], entry['disposition']) for entry in entries]
        self.assertEqual(len(keys), len(set(keys)))
        for entry in entries:
            self.assertGreater(entry['count'], 0)
            self.assertTrue(entry['disposition'] == 'preserved' or entry['reason'], entry)
        return {key: entry['count'] for key, entry in zip(keys, entries)}


class DaeGeometryTests(DaeTestCase):
    def test_units_and_axes_reach_the_same_canonical_glb(self):
        # Z_UP content looks along +Y, so a canonical (x, y, z) is written as (x, -z, y).
        z_up = np.stack([BOX[:, 0], -BOX[:, 2], BOX[:, 1]], axis=1) * 1000
        files = {'mm.dae': document(geometry(z_up, polylist(QUADS)), NODE, unit='<unit name="millimeter" meter="0.001"/>', axis='Z_UP'),
                 'm.dae': document(geometry(BOX, polylist(QUADS)), NODE),
                 'v15.dae': document(geometry(BOX, polylist(QUADS)), NODE, version='1.5.0',
                                     ns='http://www.collada.org/2008/03/COLLADASchema')}
        for name, content in files.items():
            with self.subTest(name=name):
                path = self.write(content, name)
                before = path.read_bytes()
                model = import_dae(path)
                write_glb(model, self.root / 'out.glb')
                reopened = load_character_model(self.root / 'out.glb')
                self.assertEqual(path.read_bytes(), before)
                for geometry_ in (model.geometry, reopened.geometry):
                    np.testing.assert_allclose(geometry_.meshes[0].positions, BOX[[0, 1, 3, 2, 4, 6, 7, 5]], atol=1e-6)
                report = reopened.report['meshes'][0]
                # A positive volume also proves that faces still point outward.
                self.assertAlmostEqual(report['signed_volume_m3'], 6, places=5)
                self.assertEqual(model.report['dimensions_m'], [1, 2, 3])
                self.assertIsNone(model.skeleton)
        self.assertEqual(import_dae(self.root / 'mm.dae').report['collada'], dict(version='1.4.1', unit_meter=.001, up_axis='Z_UP'))
        np.testing.assert_allclose(import_dae(self.root / 'm.dae', scale=2).geometry.meshes[0].positions.max(axis=0), [2, 4, 6])

    def test_missing_asset_declarations_use_the_format_defaults(self):
        content = document(geometry(BOX, polylist(QUADS)), NODE, unit='').replace('<up_axis>Y_UP</up_axis>', '')
        self.assertEqual(self.load(content).report['dimensions_m'], [1, 2, 3])

    def test_unusable_units_and_axes_are_refused(self):
        for unit in ('0', '-1', 'nan', 'inf', '1e9', 'x'):
            with self.subTest(unit=unit):
                self.refused(document(geometry(BOX, polylist(QUADS)), NODE, unit=f'<unit meter="{unit}"/>'), 'RIG_SCALE')
        self.refused(document(geometry(BOX, polylist(QUADS)), NODE, axis='X_UP'), 'RIG_DAE_UP_AXIS')
        nested = geometry(BOX, polylist(QUADS)).replace('<mesh>', '<asset><unit meter="0.0254"/></asset><mesh>')
        self.refused(document(nested, NODE), 'RIG_DAE_MIXED_UNITS')
        self.refused(document(geometry(BOX, polylist(QUADS)), NODE), 'RIG_SCALE', scale=float('nan'))

    def test_every_surface_primitive_covers_the_same_square(self):
        points = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0], [0, 1, 0]]
        head = '<input semantic="VERTEX" source="#g-v" offset="0"/>'
        forms = {'triangles': f'<triangles count="4">{head}<p>0 1 4 0 4 5 1 2 3 1 3 4</p></triangles>',
                 'polylist': polylist([[0, 1, 4, 5], [1, 2, 3], [1, 3, 4]]),
                 'hexagon': polylist([[0, 1, 2, 3, 4, 5]]).replace('0 1 2 3 4 5', '5 0 1 2 3 4'),
                 'polygons': f'<polygons count="2">{head}<p>0 1 4 5</p><p>1 2 3 4</p></polygons>',
                 'tristrips': f'<tristrips count="1">{head}<p>5 0 4 1 3 2</p></tristrips>',
                 'joined strip': f'<tristrips count="1">{head}<p>5 0 4 1 1 1 4 1 3 2</p></tristrips>',
                 'trifans': f'<trifans count="2">{head}<p>0 1 4 5</p><p>1 2 3 4</p></trifans>'}
        for name, primitive in forms.items():
            with self.subTest(name=name):
                mesh = self.load(document(geometry(points, primitive), NODE)).geometry.meshes[0]
                corners = mesh.positions[mesh.triangles]
                normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
                self.assertAlmostEqual(np.linalg.norm(normals, axis=1).sum() / 2, 2)
                self.assertTrue(np.all(normals[:, 2] > 0), normals)

    def test_concave_and_folded_quads(self):
        # The corner at index 1 points inward, so the 0-2 diagonal would leave the shape.
        dart = [[0, 0, 0], [1, .25, 0], [2, 0, 0], [1, 2, 0]]
        for turn in range(4):
            mesh = self.load(document(geometry(dart, polylist([np.roll(range(4), turn).tolist()])), NODE)).geometry.meshes[0]
            corners = mesh.positions[mesh.triangles]
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            self.assertTrue(np.all(normals[:, 2] > 0), turn)
            self.assertAlmostEqual(normals[:, 2].sum() / 2, 1.75)
        folded = self.load(document(geometry([[0, 0, 0], [1, 0, 0], [1, 1, .5], [0, 1, 0]], polylist([[0, 1, 2, 3]])), NODE))
        self.assertEqual(self.features(folded)['quad', 'approximated'], 1)

    def test_instances_apply_node_transforms_in_order(self):
        library = '<library_nodes><node id="L"><translate>1 0 0</translate><instance_geometry url="#g"/></node></library_nodes>'
        nodes = ('<node id="A"><translate>0 5 0</translate><rotate>0 0 1 90</rotate><scale>2 2 2</scale><instance_node url="#L"/></node>'
                 f'<node id="B"><matrix>-1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix><instance_geometry url="#g"/></node>')
        model = self.load(document(geometry(BOX, polylist(QUADS)), nodes, libraries=library))
        turned, mirrored = model.geometry.meshes
        # (1, 2, 3) moves to (2, 2, 3), scales to (4, 4, 6), turns to (-4, 4, 6) and moves up 5.
        self.assertTrue(np.any(np.all(np.isclose(turned.positions, [-4, 9, 6]), axis=1)))
        self.assertAlmostEqual(model.report['meshes'][0]['signed_volume_m3'], 48)
        np.testing.assert_allclose(mirrored.positions.min(axis=0), [-1, 0, 0])
        self.assertAlmostEqual(model.report['meshes'][1]['signed_volume_m3'], 6)

    def test_corner_attributes_materials_and_textures(self):
        (self.root / 'maps').mkdir()
        (self.root / 'maps' / 'a b.png').write_bytes(png())
        extra = (source('n', [[0, 0, 2]], 'XYZ') + source('t', [[0, 0], [1, .25]], 'ST') + source('t2', [[.5, .5]], 'ST')
                 + source('c', [[1, .5, 0]], 'RGB'))
        primitive = ('<triangles count="1" material="sym"><input semantic="VERTEX" source="#g-v" offset="0"/>'
                     '<input semantic="NORMAL" source="#n" offset="1"/><input semantic="TEXCOORD" source="#t2" offset="1" set="0"/>'
                     '<input semantic="TEXCOORD" source="#t" offset="2" set="3"/><input semantic="COLOR" source="#c" offset="1"/>'
                     '<p>0 0 0 1 0 1 2 0 1</p></triangles>')
        libraries = ('<library_images><image id="I"><init_from>./maps/a%20b.png</init_from></image></library_images>'
                     '<library_effects><effect id="E"><profile_COMMON><newparam sid="surf"><surface type="2D"><init_from>I</init_from></surface></newparam>'
                     '<newparam sid="samp"><sampler2D><source>surf</source><wrap_s>CLAMP</wrap_s></sampler2D></newparam><technique sid="c"><phong>'
                     '<emission><color>.1 .2 .3 1</color></emission><diffuse><texture texture="samp" texcoord="UV"/></diffuse>'
                     '<transparent opaque="A_ONE"><color>1 1 1 1</color></transparent><transparency><float>.5</float></transparency>'
                     '</phong></technique></profile_COMMON></effect></library_effects>'
                     '<library_materials><material id="M" name="Paint"><instance_effect url="#E"/></material></library_materials>')
        node = ('<node><instance_geometry url="#g"><bind_material><technique_common><instance_material symbol="sym" target="#M">'
                '<bind_vertex_input semantic="UV" input_semantic="TEXCOORD" input_set="3"/></instance_material></technique_common>'
                '</bind_material></instance_geometry></node>')
        content = document(geometry([[0, 0, 0], [1, 0, 0], [0, 1, 0]], primitive, extra=extra), node, libraries=libraries)
        model = self.load(content)
        mesh, material = model.geometry.meshes[0], model.geometry.materials[0]
        np.testing.assert_allclose(mesh.attributes['NORMAL'], np.tile([0, 0, 1], (3, 1)))
        np.testing.assert_allclose(mesh.attributes['TEXCOORD_1'], [[0, 1], [1, .75], [1, .75]])
        np.testing.assert_allclose(mesh.attributes['COLOR_0'], np.tile([1, .5, 0, 1], (3, 1)))
        self.assertEqual(material['name'], 'Paint')
        self.assertEqual(material['alphaMode'], 'BLEND')
        self.assertEqual(material['emissiveFactor'], [.1, .2, .3])
        self.assertEqual(material['pbrMetallicRoughness']['baseColorFactor'], [1, 1, 1, .5])
        self.assertEqual(material['pbrMetallicRoughness']['baseColorTexture'], dict(index=0, texCoord=1))
        self.assertEqual(model.geometry.samplers, [dict(wrapS=33071, wrapT=10497)])
        self.assertEqual([path.name for path in model.source_files], ['model.dae', 'a b.png'])
        self.assertEqual(self.features(model)['texture', 'preserved'], 1)
        write_glb(model, self.root / 'out.glb')
        self.assertEqual(load_character_model(self.root / 'out.glb').geometry.images[0].data, png())
        # A second header must not smuggle a different size past the pixel limit.
        for second, code in (((2, 2), 'RIG_TEXTURE_DECODE'), ((9000, 9000), 'RIG_LIMIT_TEXTURE')):
            (self.root / 'maps' / 'a b.png').write_bytes(png(second=second))
            self.refused(content, code)
        (self.root / 'maps' / 'a b.png').unlink()
        self.refused(content, 'RIG_MISSING_ASSET')
        lost = self.load(content.replace('a%20b.png', 'a.tga'))
        self.assertNotIn('baseColorTexture', lost.geometry.materials[0]['pbrMetallicRoughness'])
        self.assertEqual(self.features(lost)['texture', 'unsupported'], 1)

    def test_dropped_content_is_reported(self):
        lines = '<lines count="4"><input semantic="VERTEX" source="#g-v" offset="0"/><p>0 1 1 2 2 3 3 0</p></lines>'
        libraries = '<library_animations><animation id="a"/><animation id="b"/></library_animations><library_cameras><camera id="c"/></library_cameras>'
        nodes = NODE.replace('</node>', '<instance_camera url="#c"/><extra><technique profile="X"/></extra></node>')
        found = self.features(self.load(document(geometry(BOX, lines + polylist(QUADS)), nodes, libraries=libraries)))
        self.assertEqual(found, {('animation', 'unsupported'): 2, ('camera', 'unsupported'): 1, ('camera-instance', 'unsupported'): 1,
                                 ('extra', 'unsupported'): 1, ('line', 'unsupported'): 4, ('mesh', 'preserved'): 1})
        self.refused(document(geometry(BOX, lines), NODE), 'RIG_DAE_EMPTY')


class DaeSkeletonTests(DaeTestCase):
    """An arm of two joints, one source unit apart, along the source up axis."""
    POINTS = [[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1], [0, 0, 2], [1, 0, 2]]

    def arm(self, *, bends='', weights=None, extra='', joint_nodes=None, skeleton='<skeleton>#J0</skeleton>', bind='1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1'):
        weights = weights or [[(0, 1.)], [(0, 1.)], [(0, .5), (1, .5)], [(0, .5), (1, .5)], [(1, 1.)], [(1, 1.)]]
        flat = [pair for item in weights for pair in item]
        binds = [IDENTITY, '1 0 0 0 0 1 0 0 0 0 1 -1 0 0 0 1']
        controller = (f'<library_controllers><controller id="C"><skin source="#g"><bind_shape_matrix>{bind}</bind_shape_matrix>'
                      '<source id="j"><Name_array id="j-a" count="2">root tip</Name_array><technique_common>'
                      '<accessor source="#j-a" count="2" stride="1"><param name="JOINT" type="name"/></accessor></technique_common></source>'
                      f'<source id="b"><float_array id="b-a" count="32">{" ".join(binds)}</float_array><technique_common>'
                      '<accessor source="#b-a" count="2" stride="16"><param name="TRANSFORM" type="float4x4"/></accessor></technique_common></source>'
                      + source('w', [pair[1] for pair in flat], ['WEIGHT'])
                      + '<joints><input semantic="JOINT" source="#j"/><input semantic="INV_BIND_MATRIX" source="#b"/></joints>'
                      f'<vertex_weights count="{len(weights)}"><input semantic="JOINT" source="#j" offset="0"/>'
                      f'<input semantic="WEIGHT" source="#w" offset="1"/><vcount>{" ".join(str(len(item)) for item in weights)}</vcount>'
                      f'<v>{" ".join(f"{pair[0]} {index}" for index, pair in enumerate(flat))}</v></vertex_weights></skin></controller></library_controllers>')
        nodes = joint_nodes or (f'<node id="J0" sid="root" name="Root" type="JOINT"><node id="J1" sid="tip" name="Tip" type="JOINT">'
                                f'<translate>0 0 1</translate>{bends}</node></node>')
        nodes += f'<node id="N"><instance_controller url="#C">{skeleton}</instance_controller></node>{extra}'
        return document(geometry(self.POINTS, polylist([[0, 1, 3, 2], [2, 3, 5, 4]])), nodes, axis='Z_UP',
                        unit='<unit meter="0.01"/>', libraries=controller)

    def test_skeleton_and_weights_survive_units_axes_and_glb(self):
        model = self.load(self.arm())
        write_glb(model, self.root / 'arm.glb')
        for loaded in (model, load_character_model(self.root / 'arm.glb')):
            bones = {bone['id']: bone for bone in loaded.skeleton['bones']}
            self.assertEqual((bones['root']['parent'], bones['tip']['parent']), (None, 'root'))
            np.testing.assert_allclose(bones['tip']['head'], [0, .01, 0], atol=1e-8)
            # Units belong in positions, not in a scale hidden inside the bones.
            np.testing.assert_allclose(bones['root']['rest']['scale'], [1, 1, 1], atol=1e-6)
            mesh = loaded.geometry.meshes[0]
            np.testing.assert_allclose(mesh.positions.max(axis=0), [.01, .02, 0], atol=1e-8)
            world = evaluate_fk(loaded.skeleton)
            # Turn the tip a quarter turn about canonical Z, around its own head.
            turn = np.array([[0., -1, 0, .01], [1, 0, 0, .01], [0, 0, 1, 0], [0, 0, 0, 1]])
            world['tip'] = turn
            moved = deform_mesh(mesh, loaded.weights[mesh.id], world)
            top = np.argmin(np.linalg.norm(mesh.positions - [.01, .02, 0], axis=1))
            np.testing.assert_allclose(moved[top], [0, .02, 0], atol=1e-7)
            middle = np.argmin(np.linalg.norm(mesh.positions - [.01, .01, 0], axis=1))
            np.testing.assert_allclose(moved[middle], [.01, .015, 0], atol=1e-7)
        self.assertEqual(self.features(model), {('joint', 'preserved'): 2, ('mesh', 'preserved'): 1, ('skin', 'preserved'): 1})

    def test_bind_shape_replaces_the_instance_node_transform(self):
        content = self.arm(bind='1 0 0 5 0 1 0 0 0 0 1 0 0 0 0 1').replace('<node id="N">', '<node id="N"><translate>0 0 99</translate>')
        np.testing.assert_allclose(self.load(content).geometry.meshes[0].positions.min(axis=0), [.05, 0, 0], atol=1e-9)

    def test_only_the_strongest_influences_are_kept_and_reported(self):
        weights = [[(0, 3.), (1, 1.)], [(0, .25), (1, .5), (0, .25)], [(0, 1.)], [(0, 1.)], [(1, 1.)], [(1, 1.)]]
        model = self.load(self.arm(weights=weights))
        skin = model.weights['part-0']
        np.testing.assert_allclose(skin.weights[0], [.75, .25, 0, 0])
        np.testing.assert_allclose(sorted(skin.weights[1]), [0, 0, .5, .5])
        self.assertEqual(self.features(model)['skin-weight', 'approximated'], 1)

        importer = interop_dae._Importer(self.write(self.arm()), 1., None, True)
        importer.flatten()
        names = [f'j{i}' for i in range(6)]
        importer.nodes += [interop_dae._Element('node', dict(sid=name)) for name in names]
        importer.parents += [None] * 6; importer.depths += [0] * 6
        element = importer.root.one('library_controllers').one('controller').one('skin')
        importer.sources[id(importer.ids['j'])] = 'Name_array', ['JOINT'], names
        importer.sources[id(importer.ids['b'])] = 'float_array', ['TRANSFORM'], np.tile(np.eye(4).ravel(), (6, 1))
        importer.sources[id(importer.ids['w'])] = 'float_array', ['WEIGHT'], np.array([[.3], [.05], [.2], [.1], [.25], [.1]])
        weights = element.one('vertex_weights')
        weights.attrs['count'], weights.one('vcount').text = '1', '6'
        weights.one('v').text = '0 0 1 1 2 2 3 3 4 4 5 5'
        skin = importer.skin(interop_dae._Element('instance_controller', {}), element)
        self.assertEqual(skin['indices'].tolist(), [[0, 4, 2, 3]])
        np.testing.assert_allclose(skin['weights'], np.array([[.3, .25, .2, .1]]) / .85)
        self.assertIn(('skin-influence', 'approximated'), importer.loss.entries)

    def test_posed_scene_is_refused_unless_the_skeleton_is_left_out(self):
        content = self.arm(bends='<rotate>1 0 0 30</rotate>')
        self.refused(content, 'RIG_BIND_SHAPE')
        model = self.load(content, rig=False)
        np.testing.assert_allclose(model.geometry.meshes[0].positions.max(axis=0), [.01, .02, 0], atol=1e-9)
        self.assertIsNone(model.skeleton)
        found = self.features(model)
        self.assertEqual((found['scene-pose', 'approximated'], found['joint', 'unsupported']), (1, 2))

    def test_unskinned_parts_follow_their_nearest_bone(self):
        part = '<instance_geometry url="#g"/>'
        nodes = ('<node id="J0" sid="root" type="JOINT"><node id="J1" sid="tip" type="JOINT"><translate>0 0 1</translate>'
                 f'<node id="hat"><scale>-1 1 1</scale>{part}</node></node></node>')
        model = self.load(self.arm(joint_nodes=nodes, extra=f'<node id="prop">{part}</node>'))
        self.assertEqual([skin.joints for skin in model.weights.values()], [['tip'], ['root', 'tip'], ['import-root']])
        self.assertEqual(model.skeleton['root'], 'import-root')
        write_glb(model, self.root / 'parts.glb')
        self.assertEqual(len(load_character_model(self.root / 'parts.glb').weights), 3)

    def test_identical_repeated_armature_is_imported_once(self):
        nodes = '<node id="J0" sid="root" type="JOINT"><node id="J1" sid="tip" type="JOINT"><translate>0 0 1</translate></node></node>'
        model = self.load(self.arm(joint_nodes=nodes, extra=nodes))
        self.assertEqual(len(model.skeleton['bones']), 2)
        self.assertEqual(self.features(model)['repeated-node', 'approximated'], 1)
        self.refused(self.arm(joint_nodes=nodes, extra=nodes.replace('0 0 1', '0 0 2')), 'RIG_DAE_DUPLICATE_ID')

    def test_broken_skins_are_refused(self):
        content = self.arm()
        for old, new, code in (('root tip</Name', 'root gone</Name', 'RIG_DAE_JOINT'),
                               ('root tip</Name', 'root root</Name', 'RIG_SKIN_JOINT'),
                               ('<v>0 0', '<v>-1 0', 'RIG_DAE_SKIN'), ('<v>0 0', '<v>0 99', 'RIG_DAE_SKIN'),
                               ('<vcount>1 1 2', '<vcount>1 1 3', 'RIG_DAE_SKIN'), ('<vcount>1 1 2 2', '<vcount>-1 3 2 2', 'RIG_DAE_SKIN'),
                               ('<vcount>1 1 2', '<vcount>0 2 2', 'RIG_WEIGHTS'), ('>1.0 1.0 0.5', '>1.0 -1.0 0.5', 'RIG_WEIGHTS'),
                               ('<skin source="#g">', '<skin source="#C">', 'RIG_DAE_CONTROLLER')):
            with self.subTest(new=new):
                self.assertIn(old, content)
                self.refused(content.replace(old, new, 1), code)


class DaeHostileInputTests(DaeTestCase):
    def setUp(self):
        super().setUp()
        self.box = document(geometry(BOX, polylist(QUADS)), NODE)
        self.secret = self.root.parent / 'secret.txt'
        self.secret.write_text('do not read')

    def test_document_types_and_entities_never_expand(self):
        lol = '<!DOCTYPE x [<!ENTITY a "ha">' + ''.join(f'<!ENTITY {chr(98+i)} "{("&" + chr(97+i) + ";") * 10}">' for i in range(9)) + ']>'
        for name, head, use in (('bare', '<!DOCTYPE COLLADA>', ''), ('system', '<!DOCTYPE COLLADA SYSTEM "http://192.0.2.1/x.dtd">', ''),
                                ('external', f'<!DOCTYPE x [<!ENTITY e SYSTEM "{self.secret.as_uri()}">]>', '&e;'),
                                ('parameter', f'<!DOCTYPE x [<!ENTITY % p SYSTEM "{self.secret.as_uri()}"> %p;]>', ''),
                                ('internal', '<!DOCTYPE x [<!ENTITY e "1">]>', '&e;'), ('expansion', lol, '&j;')):
            content = self.box.replace('<?xml version="1.0" encoding="utf-8"?>', '<?xml version="1.0"?>' + head).replace('Y_UP', 'Y_UP' + use)
            for encoding in ('utf-8', 'utf-16'):
                with self.subTest(name=name, encoding=encoding):
                    self.refused(content.encode(encoding), 'RIG_DAE_DTD')
        # An entity that nothing declares is an error, never empty text.
        self.refused(self.box.replace('Y_UP', 'Y_UP&e;'), 'RIG_DAE_XML')
        self.assertEqual(self.load(self.box.replace('encoding="utf-8"', '').encode('utf-16')).geometry.vertex_count, 8)
        self.refused(self.box.replace('"utf-8"', '"utf-7"'), 'RIG_DAE_ENCODING')

    def test_references_cannot_leave_the_document_folder(self):
        (self.root.parent / 'outside.png').write_bytes(png())
        image = '<library_images><image id="I"><init_from>{}</init_from></image></library_images>'
        outside = (self.root.parent / 'outside.png').as_uri()
        for uri in (outside, '../outside.png', '%2e%2e/outside.png', 'a/../../outside.png', './../outside.png', '/etc/passwd',
                    '//host/share.png', '\\\\host\\share.png', 'C:\\a.png', 'http://192.0.2.1/a.png', 'data:image/png;base64,AA', 'a%00.png'):
            with self.subTest(uri=uri):
                # The path is refused although no material uses this image.
                self.refused(self.box.replace('<library_geometries>', image.format(uri) + '<library_geometries>'), 'RIG_PATH')
        for url in ('other.dae#g', 'http://192.0.2.1/x.dae#g', self.secret.as_uri(), ''):
            with self.subTest(url=url):
                self.refused(self.box.replace('<instance_geometry url="#g"/>', f'<instance_geometry url="{url}"/>'), 'RIG_PATH')

    def test_links_and_wrong_files_are_refused(self):
        path = self.write(self.box)
        with self.assertRaises(RigError):import_dae(self.root / 'missing.dae')
        with self.assertRaises(RigError):import_dae(self.write(self.box, 'model.xml'))
        try:(self.root / 'link.dae').symlink_to(path)
        except OSError:self.skipTest('Symbolic links are unavailable.')
        with self.assertRaises(RigError):import_dae(self.root / 'link.dae')

    def test_wrong_documents_are_refused(self):
        for old, new, code in ((NS, 'urn:other', 'RIG_DAE_FORMAT'), ('COLLADA', 'svg', 'RIG_DAE_FORMAT'),
                               ('version="1.4.1"', 'version="1.5.0"', 'RIG_DAE_VERSION'), ('</COLLADA>', '', 'RIG_DAE_XML')):
            with self.subTest(new=new):self.refused(self.box.replace(old, new), code)
        self.refused(b'', 'RIG_LIMIT_SOURCE')

    def test_accessors_and_indices_stay_inside_their_arrays(self):
        for old, new, code in (('count="8" stride="3"', 'count="9" stride="3"', 'RIG_DAE_SOURCE'),
                               ('count="8" stride="3"', 'count="4000000000" stride="0"', 'RIG_DAE_NUMBER'),
                               ('count="8" stride="3"', 'count="8" stride="2"', 'RIG_DAE_SOURCE'),
                               ('count="8" stride="3"', 'count="8" stride="3" offset="1"', 'RIG_DAE_SOURCE'),
                               ('count="24"', 'count="25"', 'RIG_DAE_NUMBER'), ('<p>0 1', '<p>-1 1', 'RIG_DAE_INDEX'),
                               ('<p>0 1', '<p>8 1', 'RIG_DAE_INDEX'), ('<p>0 1', '<p>99999999999999999999 1', 'RIG_DAE_NUMBER'),
                               ('<p>0 1', '<p>1', 'RIG_DAE_POLYGON'), ('<vcount>4 4', '<vcount>2 6', 'RIG_DAE_POLYGON'),
                               ('<vcount>4 4', '<vcount>-4 12', 'RIG_DAE_POLYGON'), ('offset="0"/><vcount>', 'offset="1000000000"/><vcount>', 'RIG_DAE_INPUT'),
                               ('>0.0 0.0 0.0', '>nan 0.0 0.0', 'RIG_NONFINITE'), ('>0.0 0.0 0.0', '>1e999 0.0 0.0', 'RIG_NONFINITE'),
                               ('>0.0 0.0 0.0', '>1_0 0.0 0.0', 'RIG_DAE_NUMBER'), ('>0.0 0.0 0.0', '>1e300 0.0 0.0', 'RIG_DAE_RANGE'),
                               ('<node id="N">', '<node id="N"><scale>1 0 1</scale>', 'RIG_SINGULAR_TRANSFORM'),
                               ('<node id="N">', '<node id="N"><lookat>0 0 1 0 0 0 0 1 0</lookat>', 'RIG_DAE_TRANSFORM')):
            with self.subTest(new=new):
                self.assertIn(old, self.box)
                self.refused(self.box.replace(old, new, 1), code)

    def test_node_instancing_cannot_loop_or_multiply(self):
        loop = '<library_nodes><node id="A"><instance_node url="#B"/></node><node id="B"><instance_node url="#A"/></node></library_nodes>'
        self.refused(document(geometry(BOX, polylist(QUADS)), '<node><instance_node url="#A"/></node>', libraries=loop), 'RIG_DAE_CYCLE')
        doubling = ''.join(f'<node id="D{i}">' + f'<instance_node url="#D{i+1}"/>' * 2 + '</node>' for i in range(40))
        doubling = f'<library_nodes>{doubling}<node id="D40"/></library_nodes>'
        content = document(geometry(BOX, polylist(QUADS)), '<node><instance_node url="#D0"/></node>', libraries=doubling)
        with mock.patch.object(interop_dae, 'MAX_SCENE_NODES', 512):
            self.refused(content, 'RIG_DAE_LIMIT_NODES')

    def test_size_budgets_stop_before_large_allocations(self):
        self.refused(self.box, 'RIG_LIMIT_SOURCE', limits=dict(source_bytes=100))
        self.refused(self.box, 'RIG_LIMIT_TRIANGLES', limits=dict(triangles=11))
        self.refused(self.box, 'RIG_LIMIT_VERTICES', limits=dict(vertices=7))
        self.refused(self.box, 'RIG_DAE_LIMIT_ELEMENTS', limits=dict(memory_bytes=4096 * 10))
        # Each placed copy counts, although the mesh is stored only once.
        self.refused(self.box.replace(NODE, NODE.replace(' id="N"', '') * 3), 'RIG_LIMIT_TRIANGLES', limits=dict(triangles=30))
        self.refused(self.box.replace(NODE, '<node>' * 2000 + '</node>' * 2000), 'RIG_DAE_LIMIT_DEPTH')
        ring = [[np.cos(a), np.sin(a), 0] for a in np.linspace(0, 6, 200)]
        with mock.patch.object(interop_dae, 'MAX_POLYGON_WORK', 60000):
            self.refused(document(geometry(ring, polylist([list(range(200))] * 2)), NODE), 'RIG_DAE_LIMIT_POLYGONS')

    def test_one_array_read_many_times_is_charged_each_time(self):
        importer = interop_dae._Importer(self.write(self.box), 1., None, True)
        before = importer.numbers
        importer.source(importer.ids['g-p'])
        self.assertEqual(importer.numbers - before, 48)
        importer.source(importer.ids['g-p'])
        self.assertEqual(importer.numbers - before, 48)
        importer.sources.clear()
        importer.limits['memory_bytes'] = importer.numbers * 32
        with self.assertRaises(RigError) as caught:importer.source(importer.ids['g-p'])
        self.assertEqual(caught.exception.report['code'], 'RIG_DAE_LIMIT_NUMBERS')


class DaeCommandTests(DaeTestCase):
    def run_command(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = interop_dae.main([str(value) for value in arguments])
        return code, out.getvalue(), err.getvalue()

    def test_command_writes_glb_and_report(self):
        path = self.write(document(geometry(BOX, polylist(QUADS)), NODE))
        output, report = self.root / 'box.glb', self.root / 'box.json'
        code, out, err = self.run_command('--input', path, '--output', output, '--report', report)
        self.assertEqual((code, err), (0, ''))
        result = json.loads(out)
        self.assertEqual((result['output']['triangles'], result['output']['joints'], result['dimensions_m']), (12, 0, [1, 2, 3]))
        self.assertNotIn(str(self.root), out)
        self.assertEqual(json.loads(report.read_text())['loss'], result['loss'])
        first = output.read_bytes()
        self.run_command('--input', path, '--output', output)
        self.assertEqual(output.read_bytes(), first)

    def test_failure_leaves_the_destination_alone(self):
        path = self.write('<!DOCTYPE COLLADA>' + document(geometry(BOX, polylist(QUADS)), NODE)[38:])
        output = self.root / 'box.glb'
        output.write_bytes(b'keep')
        code, out, err = self.run_command('--input', path, '--output', output)
        self.assertEqual((code, out, json.loads(err)['error']['code']), (2, '', 'RIG_DAE_DTD'))
        self.assertEqual(output.read_bytes(), b'keep')
        self.assertEqual(self.run_command('--input', path, '--output', self.root / 'box.dae')[0], 2)


if __name__ == '__main__':
    unittest.main()
