from copy import deepcopy
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import model3d_semantic as semantic
import model3d_semantic_io as semantic_io
from model3d_interchange import export_mesh
from model3d_primitives import primitive
from model3d_semantic import (SemanticAsset, change_material, combine_parts, create_asset, duplicate_part,
                              evaluated_geometry, group_parts, label_part, part_signatures, reparent_part,
                              replace_part, set_visibility, split_part, transform_part, validate_asset, world_matrices)
from model3d_semantic_io import load_asset, save_asset
from rig_errors import RigError, atomic_json, object_hash, read_json
from rig_import import load_character_model
from rig_models import Geometry, Mesh, TextureImage

RED = {'pbrMetallicRoughness': {'baseColorFactor': [1, 0, 0, 1]}}


def move(x=0, y=0, z=0):
    result = np.eye(4)
    result[:3, 3] = [x, y, z]
    return result


def turn_z(degrees):
    result, angle = np.eye(4), np.radians(degrees)
    result[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    return result


def png(color):
    stream = io.BytesIO()
    Image.new('RGB', (2, 2), color).save(stream, 'PNG')
    return stream.getvalue()


def triangle(name='tri', **changes):
    """One triangle with every kind of data that a native mesh can hold."""
    values = dict(
        attributes={'NORMAL': np.tile([0., 0, 1], (3, 1)), 'TANGENT': np.tile([1., 0, 0, 1], (3, 1)),
                    'TEXCOORD_0': np.array([[0., 0], [1, 0], [0, 1]]), 'COLOR_0': np.eye(4)[:3]},
        morphs={'smile': {'POSITION': np.full((3, 3), .25), 'NORMAL': np.zeros((3, 3))}},
        region='face', source_node=3, morph_defaults={'smile': .5})
    values.update(changes)
    return Mesh(name, np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]), **values)


def figure():
    """A body with a head 1.5 m up and a hat on the head."""
    meshes = [primitive('box', dict(width=1, height=2, depth=1), name='body').mesh,
              primitive('box', dict(width=.5, height=.5, depth=.5), name='head').mesh,
              primitive('cone', dict(radius=.2, height=.4, segments=8), name='hat').mesh]
    asset = create_asset(Geometry(meshes, materials=[{'name': 'skin'}]), asset_id='figure')
    asset = reparent_part(asset, 'head', 'body')
    asset = reparent_part(asset, 'hat', 'head')
    asset = transform_part(asset, 'hat', move(y=.4))
    return transform_part(asset, 'head', move(y=1.5))


def corners(geometry, *names):
    """The triangles as points in a fixed order, whatever mesh or vertex number they have."""
    meshes = geometry.by_id()
    rows = np.concatenate([meshes[name].positions[meshes[name].triangles].reshape(-1, 9) for name in names or meshes])
    return rows[np.lexsort(np.round(rows, 6).T)]


class PartsTestCase(unittest.TestCase):
    def refuses(self, code, call, *args, **options):
        with self.assertRaises(RigError) as caught:
            call(*args, **options)
        self.assertEqual(caught.exception.report['code'], code, caught.exception)
        return caught.exception

    def assert_same_place(self, first, second, *names):
        np.testing.assert_allclose(corners(evaluated_geometry(first), *names),
                                   corners(evaluated_geometry(second), *names), atol=1e-9)


class EditTests(PartsTestCase):
    def setUp(self):
        self.asset = figure()

    def test_every_mesh_starts_as_a_part_of_its_own(self):
        source = Geometry([triangle('left arm'), triangle('left/arm'), triangle('ok:1', region='')], materials=[{}])
        asset = create_asset(source, asset_id='robot', evidence=[b'the original file'])
        self.assertEqual(list(asset.parts), ['left-arm', 'left-arm:2', 'ok:1'])
        digest = hashlib.sha256(b'the original file').hexdigest()
        self.assertEqual(asset.evidence, {digest: b'the original file'})
        self.assertEqual(asset.parts['ok:1'], dict(
            parent=None, meshes=['ok:1'], matrix=np.eye(4).tolist(), pivot=[0, 0, 0], visible=True,
            semantic='unknown', side='unknown', attachments=[], evidence=[digest]))
        self.assertEqual((asset.id, asset.version, asset.history, asset.fixture), ('robot', 1, [], False))
        asset.geometry.meshes[0].positions[0, 0] = 9
        asset.geometry.materials[0]['name'] = 'changed'
        self.assertEqual((source.meshes[0].id, source.meshes[0].positions[0, 0], source.materials), ('left arm', 0, [{}]))

    def test_whole_number_positions_become_exact_floats(self):
        mesh = triangle(attributes={}, morphs={}, morph_defaults={})
        mesh.positions = mesh.positions.astype(np.int64)
        self.assertEqual(create_asset(Geometry([mesh], materials=[{}])).geometry.meshes[0].positions.dtype, np.float64)
        mesh.positions[0, 0] = 2**60 + 1
        self.refuses('MODEL3D_PART_GEOMETRY', create_asset, Geometry([mesh], materials=[{}]))

    def test_an_edit_returns_a_new_revision_and_leaves_the_old_one_alone(self):
        half = list(range(6)), list(range(6, 12))
        before, signatures = deepcopy(self.asset), part_signatures(self.asset)
        edits = {
            'transform': (transform_part, 'head', move(1)),
            'reparent': (reparent_part, 'hat', None),
            'group': (group_parts, 'all', ['body']),
            'visibility': (set_visibility, 'hat', False),
            'duplicate': (duplicate_part, 'head', 'copy'),
            'replace': (replace_part, 'hat', [triangle()]),
            'split': (split_part, 'head', dict(front=half[0], back=half[1])),
            'material': (change_material, 'head', RED),
        }
        for operation, (call, *args) in edits.items():
            with self.subTest(operation):
                result = call(self.asset, *args)
                self.assertEqual(result.version, self.asset.version + 1)
                self.assertEqual(result.history[:-1], self.asset.history)
                self.assertEqual((result.history[-1]['version'], result.history[-1]['operation']), (result.version, operation))
                self.assertNotEqual(part_signatures(result), signatures)
                for mesh in result.geometry.meshes:
                    mesh.positions[:] = 7
                    for values in mesh.attributes.values():
                        values[:] = 7
                for part in result.parts.values():
                    part['matrix'][0][0] = 7
                self.assertEqual(part_signatures(self.asset), signatures)
                self.assertEqual((self.asset.version, self.asset.history), (before.version, before.history))
        label = label_part(self.asset, 'head', semantic='head')
        self.assertEqual(label.history[-1], dict(version=6, operation='label', parts=['head'], created=[]))
        split = split_part(self.asset, 'head', dict(front=half[0], back=half[1]))
        self.assertEqual(split.history[-1], dict(version=6, operation='split', parts=['head'], created=['front', 'back']))

    def test_a_part_moves_with_its_parent(self):
        moved = transform_part(self.asset, 'body', move(x=3))
        np.testing.assert_allclose(world_matrices(moved)['hat'][:3, 3], [3, 1.9, 0])
        self.assertAlmostEqual(evaluated_geometry(moved).by_id()['head'].positions[:, 0].min(), 2.75)

    def test_a_relative_transform_turns_around_the_pivot(self):
        neck = label_part(self.asset, 'head', pivot=(0, -.25, 0))
        turned = transform_part(neck, 'head', turn_z(90), relative=True)
        world = world_matrices(turned)['head']
        np.testing.assert_allclose(world @ [0, -.25, 0, 1], [0, 1.25, 0, 1], atol=1e-12)
        np.testing.assert_allclose(world @ [0, .25, 0, 1], [-.5, 1.25, 0, 1], atol=1e-12)
        twice = transform_part(turned, 'head', turn_z(-90), relative=True)
        np.testing.assert_allclose(twice.parts['head']['matrix'], self.asset.parts['head']['matrix'], atol=1e-12)
        absolute = transform_part(neck, 'head', turn_z(90))
        np.testing.assert_allclose(absolute.parts['head']['matrix'], turn_z(90))

    def test_reparenting_keeps_the_place_or_the_local_matrix(self):
        body = transform_part(self.asset, 'body', move(2) @ turn_z(30) @ np.diag([3, 1, .5, 1]))
        head = transform_part(body, 'head', move(y=1.5) @ turn_z(40))
        for parent in (None, 'body', 'head'):
            with self.subTest(parent):
                self.assert_same_place(head, reparent_part(head, 'hat', parent))
        self.assertEqual(reparent_part(head, 'hat', 'head').parts['hat']['matrix'], head.parts['hat']['matrix'])
        loose = reparent_part(head, 'hat', 'body', preserve_world=False)
        self.assertEqual(loose.parts['hat']['matrix'], move(y=.4).tolist())
        np.testing.assert_allclose(world_matrices(loose)['hat'], world_matrices(head)['body'] @ move(y=.4))
        self.assertEqual(world_matrices(reparent_part(head, 'hat', 'body'))['hat'][3].tolist(), [0, 0, 0, 1])

    def test_a_group_leaves_its_parts_where_they_are(self):
        asset = transform_part(self.asset, 'body', move(2) @ turn_z(30) @ np.diag([3, 1, .5, 1]))
        loose = reparent_part(asset, 'hat', None)
        grouped = group_parts(loose, 'top', ('hat', 'head'), parent='body')
        self.assertEqual((grouped.parts['top']['parent'], grouped.parts['top']['meshes']), ('body', []))
        self.assertEqual([grouped.parts[key]['parent'] for key in ('hat', 'head')], ['top', 'top'])
        self.assertEqual(grouped.parts['head']['matrix'], asset.parts['head']['matrix'])
        self.assert_same_place(asset, grouped)
        moved = transform_part(grouped, 'top', move(y=1))
        self.assertGreater(world_matrices(moved)['hat'][1, 3], world_matrices(grouped)['hat'][1, 3])
        self.assertIsNone(group_parts(asset, 'root', ['body']).parts['root']['parent'])

    def test_hiding_a_part_hides_everything_below_it(self):
        hidden = set_visibility(self.asset, 'head', False)
        self.assertEqual([mesh.id for mesh in evaluated_geometry(hidden).meshes], ['body'])
        self.assertEqual([mesh.id for mesh in evaluated_geometry(hidden, include_hidden=True).meshes], ['body', 'head', 'hat'])
        evaluated_geometry(hidden).materials[0]['name'] = 'changed'
        self.assertEqual(hidden.geometry.materials, [{'name': 'skin'}])
        self.assertNotEqual(part_signatures(hidden)['hat'], part_signatures(self.asset)['hat'])
        self.refuses('MODEL3D_PART_HIDDEN', evaluated_geometry, set_visibility(self.asset, 'body', False))

    def test_a_label_changes_only_the_given_fields(self):
        given = [dict(id='crown', point=[0, .25, 0], target='hat')]
        asset = label_part(self.asset, 'head', semantic='Kopf', side='left', pivot=[0, 1, 0], attachments=given)
        again = label_part(asset, 'head', semantic='head')
        self.assertEqual({**asset.parts['head'], 'semantic': 'head'}, again.parts['head'])
        self.assertEqual(label_part(asset, 'head', attachments=[]).parts['head']['attachments'], [])
        asset.parts['head']['attachments'][0]['point'][0] = 9
        self.assertEqual(given[0]['point'][0], 0)
        # Whole numbers far beyond 64 bits are still numbers.
        self.assertEqual(label_part(asset, 'head', pivot=[10**30, 0, 0]).parts['head']['pivot'], [1e30, 0, 0])

    def test_a_duplicate_is_a_separate_copy_of_the_whole_branch(self):
        asset = label_part(self.asset, 'head', semantic='head', attachments=[
            dict(id='crown', point=[0, .25, 0], target='hat'), dict(id='neck', point=[0, -.25, 0], target='body')])
        asset = label_part(asset, 'body', attachments=[dict(id='top', point=[0, 1, 0], target='head')])
        copied = duplicate_part(asset, 'head', 'second')
        self.assertEqual(set(copied.parts) - set(asset.parts), {'second', 'second:hat'})
        self.assertEqual(copied.history[-1]['created'], ['second', 'second:hat'])
        self.assertEqual((copied.parts['second']['parent'], copied.parts['second:hat']['parent']), ('body', 'second'))
        self.assertEqual([item['target'] for item in copied.parts['second']['attachments']], ['second:hat', 'body'])
        self.assertEqual({key: copied.parts[key] for key in asset.parts}, asset.parts)
        world = evaluated_geometry(copied)
        np.testing.assert_allclose(corners(world, 'second:head', 'second:hat'), corners(world, 'head', 'hat'))
        copied.geometry.by_id()['second:head'].positions[:] = 9
        self.assertLess(copied.geometry.by_id()['head'].positions.max(), 9)
        taken = replace_part(asset, 'hat', [triangle('second:head')])
        self.assertEqual(duplicate_part(taken, 'head', 'second').parts['second']['meshes'], ['second:head:2'])

    def test_a_replacement_keeps_place_labels_and_material(self):
        asset = change_material(label_part(self.asset, 'head', semantic='head'), 'head', RED)
        new = [triangle('hat'), triangle('hat'), triangle('head')]
        for mesh in new:
            mesh.material = 77
        result = replace_part(asset, 'head', new, evidence=[b'new file'])
        # 'hat' belongs to another part and 'head' becomes free, because its mesh goes.
        self.assertEqual(result.parts['head']['meshes'], ['hat:2', 'hat:3', 'head'])
        self.assertEqual({result.geometry.by_id()[name].material for name in result.parts['head']['meshes']}, {1})
        self.assertEqual({**result.parts['head'], 'meshes': ['head'], 'evidence': []}, asset.parts['head'])
        self.assertEqual(result.parts['head']['evidence'], [hashlib.sha256(b'new file').hexdigest()])
        self.assertEqual(list(result.evidence.values()), [b'new file'])
        self.assertEqual([(mesh.id, mesh.material) for mesh in new], [('hat', 77), ('hat', 77), ('head', 77)])
        explicit = replace_part(asset, 'head', new, material=0)
        self.assertEqual(explicit.geometry.by_id()['head'].material, 0)
        empty = group_parts(asset, 'empty', ['body'])
        self.refuses('MODEL3D_PART_MATERIAL', replace_part, empty, 'empty', new)
        self.assertEqual(len(replace_part(empty, 'empty', new, material=1).parts['empty']['meshes']), 3)

    def test_the_pieces_of_a_split_are_the_same_triangles(self):
        asset = label_part(set_visibility(self.asset, 'head', False), 'head', semantic='head', side='left', pivot=[0, 1, 0],
                           attachments=[dict(id='crown', point=[0, 0, 0], target=None)])
        split = split_part(asset, 'head', {'front': [11, 0, 1], 'back': list(range(2, 11))})
        source, parts = asset.geometry.by_id()['head'], split.geometry.by_id()
        for key, faces in (('front', [11, 0, 1]), ('back', range(2, 11))):
            piece = parts[key + ':mesh']
            np.testing.assert_array_equal(piece.positions[piece.triangles], source.positions[source.triangles[list(faces)]])
            np.testing.assert_array_equal(piece.attributes['NORMAL'][piece.triangles],
                                          source.attributes['NORMAL'][source.triangles[list(faces)]])
            self.assertEqual(len(np.unique(piece.triangles)), len(piece.positions))
            self.assertEqual(split.parts[key], dict(
                parent='head', meshes=[key + ':mesh'], matrix=np.eye(4).tolist(), pivot=[0, 1, 0], visible=True,
                semantic='head', side='left', attachments=[], evidence=[]))
        self.assertEqual(split.parts['head'], {**asset.parts['head'], 'meshes': []})
        split.parts['front']['pivot'][0] = 9
        self.assertEqual([split.parts[key]['pivot'][0] for key in ('head', 'back')], [0, 0])
        # Showing the part again shows its pieces.
        self.assert_same_place(self.asset, set_visibility(split, 'head', True))

    def test_split_and_combine_keep_every_kind_of_vertex_data(self):
        mesh = triangle()
        mesh.triangles = np.array([[0, 1, 2], [0, 1, 2]])
        asset = create_asset(Geometry([mesh], materials=[{}]), evidence=[b'file', b'second'])
        split = split_part(asset, 'tri', {'a': [0], 'b': [1]})
        joined = combine_parts(split, ['a', 'b'], 'joined')
        for piece in [*split.geometry.meshes, joined.geometry.meshes[0]]:
            with self.subTest(piece.id):
                self.assertEqual(piece.morph_defaults, {'smile': .5})
                for found, expected in [(piece.attributes, mesh.attributes), (piece.morphs['smile'], mesh.morphs['smile'])]:
                    self.assertEqual(set(found), set(expected))
                    for name, values in expected.items():
                        np.testing.assert_allclose(found[name], np.tile(values, (len(piece.positions) // 3, 1)))
        self.assertEqual((joined.geometry.meshes[0].id, joined.geometry.meshes[0].name, joined.geometry.meshes[0].region,
                          joined.geometry.meshes[0].source_node), ('joined:mesh', 'joined', '', -1))
        self.assertEqual([part['evidence'] for part in joined.parts.values()], [sorted(asset.evidence)] * 2)
        split.geometry.meshes[0].morph_defaults['smile'] = 0
        self.assertEqual(split.geometry.meshes[1].morph_defaults, {'smile': .5})

    def test_combined_parts_stay_where_they_were(self):
        asset = transform_part(self.asset, 'body', move(1) @ turn_z(20))
        asset = duplicate_part(asset, 'head', 'mirrored')
        asset = transform_part(asset, 'mirrored', move(x=2) @ turn_z(50) @ np.diag([-2, 1, 1, 1]))
        asset = label_part(asset, 'mirrored', semantic='head', side='left', attachments=[
            dict(id='crown', point=[0, 1, 0], target='mirrored:hat'), dict(id='link', point=[0, 0, 0], target='head')])
        asset = label_part(asset, 'head', semantic='head', side='right', attachments=[dict(id='crown', point=[0, 1, 0], target=None)])
        asset = label_part(asset, 'body', attachments=[dict(id='neck', point=[0, 1, 0], target='mirrored')])
        joined = combine_parts(asset, ['head', 'mirrored'], 'heads')
        np.testing.assert_allclose(corners(evaluated_geometry(joined)), corners(evaluated_geometry(asset)), atol=1e-9)
        before, after = evaluated_geometry(asset).by_id(), evaluated_geometry(joined).by_id()['heads:mesh']
        np.testing.assert_allclose(after.attributes['NORMAL'], np.concatenate(
            [before[name].attributes['NORMAL'] for name in ('head', 'mirrored:head')]), atol=1e-9)
        self.assertEqual(set(joined.parts), {'body', 'hat', 'mirrored:hat', 'heads'})
        self.assertEqual({key: joined.parts[key]['parent'] for key in ('heads', 'hat', 'mirrored:hat')},
                         {'heads': 'body', 'hat': 'heads', 'mirrored:hat': 'heads'})
        new = joined.parts['heads']
        self.assertEqual((new['semantic'], new['side'], new['visible']), ('head', 'unknown', True))
        self.assertEqual([(item['id'], item['target']) for item in new['attachments']],
                         [('crown', None), ('crown:2', 'mirrored:hat'), ('link', None)])
        for item, point in zip(new['attachments'], ([0, 2.5, 0], [2 - np.sin(np.radians(50)), np.cos(np.radians(50)), 0], [2, 0, 0])):
            np.testing.assert_allclose(item['point'], point, atol=1e-12)
        self.assertEqual(joined.parts['body']['attachments'][0]['target'], 'heads')
        hidden = set_visibility(set_visibility(asset, 'head', False), 'mirrored', False)
        self.assertFalse(combine_parts(hidden, ['head', 'mirrored'], 'heads').parts['heads']['visible'])

    def test_many_long_names_can_be_combined(self):
        names = [f'{index:03}-' + 'n' * 96 for index in range(200)]
        asset = create_asset(Geometry([triangle(name) for name in names], materials=[{}]))
        joined = combine_parts(asset, names, 'all')
        self.assertEqual(joined.history[-1], dict(version=2, operation='combine', parts=names, created=['all']))
        self.assertEqual(joined.geometry.triangle_count, 200)

    def test_repeated_split_and_combine_does_not_pile_up_records(self):
        asset, current = self.asset, 'head'
        for index in range(25):
            asset = split_part(asset, current, {f'a{index}': list(range(6)), f'b{index}': list(range(6, 12))})
            asset = combine_parts(asset, [f'a{index}', f'b{index}'], f'c{index}')
            current = f'c{index}'
        self.assertEqual({**asset.parts['c24'], 'parent': 'head', 'meshes': []}, {**asset.parts['c0'], 'parent': 'head'})
        self.assert_same_place(self.asset, asset)

    def test_a_new_material_replaces_only_what_the_part_used(self):
        first = change_material(self.asset, 'head', RED)
        self.assertEqual(first.geometry.materials, [{'name': 'skin'}, RED])
        self.assertEqual({mesh.id: mesh.material for mesh in first.geometry.meshes}, {'body': 0, 'head': 1, 'hat': 0})
        asset = first
        for index in range(50):
            asset = change_material(asset, 'head', {'name': str(index)})
        self.assertEqual(asset.geometry.materials, [{'name': 'skin'}, {'name': '49'}])
        self.assertEqual(first.geometry.materials[1], RED)
        first.geometry.materials[1]['name'] = 'changed'
        self.assertNotIn('name', RED)
        two = replace_part(asset, 'head', [triangle('a'), triangle('b')])
        two.geometry.by_id()['a'].material = 0
        both = change_material(two, 'head', RED)
        self.assertEqual({both.geometry.by_id()[name].material for name in ('a', 'b')}, {1})
        self.assertEqual(both.geometry.materials, [{'name': 'skin'}, RED])

    def test_a_material_declares_its_extensions(self):
        material = {'extensions': {'KHR_materials_clearcoat': {'clearcoatFactor': 1}}, 'extras': {'extensions': {'private': {}}}}
        asset = change_material(change_material(self.asset, 'head', material), 'hat', material)
        self.assertEqual(asset.geometry.extensions_used, ['KHR_materials_clearcoat'])
        self.assertEqual(self.asset.geometry.extensions_used, [])

    def test_a_signature_follows_the_pixels_of_every_texture(self):
        def signatures(first, second, wrap=10497):
            material = {'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}},
                        'extensions': {'KHR_materials_clearcoat': {'clearcoatTexture': {'index': 1}}}}
            geometry = Geometry([triangle('a'), triangle('b', material=1)], [material, {}],
                                [TextureImage('one', 'image/png', first), TextureImage('two', 'image/png', second)],
                                [{'source': 0}, {'source': 1, 'sampler': 0}], [{'wrapS': wrap}])
            return part_signatures(create_asset(geometry))
        base = signatures(png('red'), png('blue'))
        self.assertEqual(base, signatures(png('red'), png('blue')))
        for other in (signatures(png('lime'), png('blue')), signatures(png('red'), png('lime')),
                      signatures(png('red'), png('blue'), 33071)):
            self.assertNotEqual(base['a'], other['a'])
            self.assertEqual(base['b'], other['b'])

    def test_a_signature_skips_what_is_not_a_texture(self):
        for index in (99, -1, None, '0', True):
            asset = change_material(self.asset, 'head', {'extensions': {'VENDOR_glow': {'glowTexture': {'index': index}}}})
            self.assertEqual(len(part_signatures(asset)), 3)

    def test_a_signature_covers_all_mesh_data(self):
        base = part_signatures(create_asset(Geometry([triangle()], materials=[{}])))
        def changed(change):
            mesh = triangle()
            change(mesh)
            return part_signatures(create_asset(Geometry([mesh], materials=[{}])))
        def reverse(mesh):
            mesh.triangles = mesh.triangles[:, ::-1]
        for name, change in {
            'position': lambda mesh: mesh.positions.__setitem__((0, 0), 1e-9), 'winding': reverse,
            'color': lambda mesh: mesh.attributes['COLOR_0'].__setitem__((0, 0), .5),
            'morph': lambda mesh: mesh.morphs['smile']['POSITION'].__setitem__((0, 0), .5),
            'default': lambda mesh: mesh.morph_defaults.update(smile=.25),
        }.items():
            with self.subTest(name):
                self.assertNotEqual(changed(change), base)

    def test_the_history_keeps_the_latest_edits(self):
        with patch.object(semantic, 'MAX_HISTORY', 3):
            asset = set_visibility(self.asset, 'hat', False)
        self.assertEqual([record['version'] for record in asset.history], [4, 5, 6])
        with patch.object(semantic, 'MAX_HISTORY_NAMES', 5):
            asset = group_parts(self.asset, 'top', ['body'])
            self.assertEqual([record['version'] for record in asset.history], [3, 4, 5, 6])
            asset = duplicate_part(asset, 'body', 'copy')
            self.assertEqual([record['version'] for record in asset.history], [7])
        validate_asset(asset)

    def test_the_visible_model_exports_with_the_existing_exporter(self):
        asset = change_material(set_visibility(self.asset, 'hat', False), 'head', RED)
        with tempfile.TemporaryDirectory() as folder:
            export_mesh(evaluated_geometry(asset), Path(folder) / 'out')
            model = load_character_model(Path(folder) / 'out/model.glb').geometry
        self.assertEqual([mesh.id for mesh in model.meshes], ['body', 'head'])
        np.testing.assert_allclose(corners(model), corners(evaluated_geometry(asset)), atol=1e-6)
        self.assertEqual(model.materials[model.by_id()['head'].material]['pbrMetallicRoughness']['baseColorFactor'], [1, 0, 0, 1])

    def test_no_edit_loses_the_test_fixture_mark(self):
        marked = triangle('marked')
        marked.fixture = True
        half = dict(front=list(range(6)), back=list(range(6, 12)))
        self.assertFalse(any(getattr(mesh, 'fixture', False) for mesh in evaluated_geometry(self.asset).meshes))
        for asset in (create_asset(self.asset.geometry, fixture=True), create_asset(Geometry([marked, *self.asset.geometry.meshes], materials=[{}])),
                      replace_part(create_asset(self.asset.geometry), 'hat', [triangle()], fixture=True),
                      replace_part(create_asset(self.asset.geometry), 'hat', [marked])):
            split = split_part(duplicate_part(asset, 'head', 'copy'), 'head', half)
            joined = change_material(combine_parts(split, ['front', 'back'], 'joined'), 'joined', RED)
            for result in (asset, split, joined, replace_part(joined, 'joined', [triangle()])):
                self.assertTrue(result.fixture)
                self.assertTrue(all(mesh.fixture for mesh in evaluated_geometry(result).meshes))
        both = create_asset(Geometry([triangle('plain'), marked], materials=[{}]))
        self.assertTrue(combine_parts(both, ['plain', 'marked'], 'joined').geometry.meshes[0].fixture)


class RefusalTests(PartsTestCase):
    def setUp(self):
        self.asset = figure()

    def test_edits_refuse_what_they_cannot_do(self):
        asset = self.asset
        two = replace_part(asset, 'hat', [triangle('one'), triangle('two')])
        textured = {'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}
        singular, sheet = np.zeros((4, 4)), np.eye(4)
        sheet[:2, :2] = [[1, 1], [0, 1e-13]]
        projective, tiny = np.eye(4), np.diag([1e-101, 1, 1, 1])
        projective[3, 0] = 1
        half = [0, 1, 2, 3, 4, 5]
        apart = reparent_part(asset, 'hat', 'body')
        striped = replace_part(apart, 'hat', [triangle()])
        other = change_material(apart, 'hat', RED)
        cases = [
            ('MODEL3D_PART_UNKNOWN', transform_part, 'arm', np.eye(4)),
            ('MODEL3D_PART_UNKNOWN', transform_part, ['head'], np.eye(4)),
            ('MODEL3D_PART_UNKNOWN', reparent_part, 'head', 'arm'),
            ('MODEL3D_PART_UNKNOWN', reparent_part, 'head', ['body']),
            ('MODEL3D_PART_UNKNOWN', group_parts, 'new', ['arm']),
            ('MODEL3D_PART_UNKNOWN', group_parts, 'new', ['body'], dict(parent='arm')),
            ('MODEL3D_PART_NUMBERS', transform_part, 'head', None),
            ('MODEL3D_PART_NUMBERS', transform_part, 'head', np.eye(3)),
            ('MODEL3D_PART_NUMBERS', transform_part, 'head', np.eye(4) * np.nan),
            ('MODEL3D_PART_NUMBERS', transform_part, 'head', (np.eye(4) > 0).tolist()),
            ('MODEL3D_PART_NUMBERS', transform_part, 'head', move(x=1e101)),
            ('MODEL3D_PART_MATRIX', transform_part, 'head', singular),
            ('MODEL3D_PART_MATRIX', transform_part, 'head', sheet),
            ('MODEL3D_PART_MATRIX', transform_part, 'head', projective),
            ('MODEL3D_PART_MATRIX', transform_part, 'head', tiny),
            ('MODEL3D_PART_HIERARCHY', reparent_part, 'body', 'hat'),
            ('MODEL3D_PART_HIERARCHY', reparent_part, 'body', 'body'),
            ('MODEL3D_PART_HIERARCHY', group_parts, 'new', ['body'], dict(parent='head')),
            ('MODEL3D_PART_SELECTION', group_parts, 'new', 'body'),
            ('MODEL3D_PART_SELECTION', group_parts, 'new', []),
            ('MODEL3D_PART_SELECTION', group_parts, 'new', ['body', 'body']),
            ('MODEL3D_PART_SELECTION', group_parts, 'new', ['hat', 'body']),
            ('MODEL3D_PART_ID', group_parts, 'head', ['body']),
            ('MODEL3D_PART_ID', group_parts, 'no spaces', ['body']),
            ('MODEL3D_PART_ID', group_parts, 'line\n', ['body']),
            ('MODEL3D_PART_ID', group_parts, 7, ['body']),
            ('MODEL3D_PART', set_visibility, 'head', 1),
            ('MODEL3D_PART_ID', duplicate_part, 'head', 'body'),
            ('MODEL3D_PART_ID', duplicate_part, 'head', 'n' * 125),
            ('MODEL3D_PART_GEOMETRY', replace_part, 'head', triangle()),
            ('MODEL3D_PART_GEOMETRY', replace_part, 'head', []),
            ('MODEL3D_PART_GEOMETRY', replace_part, 'head', ['mesh']),
            ('MODEL3D_PART_GEOMETRY', replace_part, 'head', [triangle(attributes={'NORMAL': [[0, 0, 1]] * 3})]),
            ('RIG_MATERIAL', replace_part, 'head', [triangle()], dict(material=1)),
            ('RIG_MATERIAL', replace_part, 'head', [triangle()], dict(material=[0])),
            ('MODEL3D_PART_FIXTURE', replace_part, 'head', [triangle()], dict(fixture='no')),
            ('MODEL3D_PART_EVIDENCE', replace_part, 'head', [triangle()], dict(evidence=b'file')),
            ('MODEL3D_PART_EVIDENCE', replace_part, 'head', [triangle()], dict(evidence=['file'])),
            ('MODEL3D_PART_EVIDENCE', replace_part, 'head', [triangle()], dict(evidence=[b''])),
            ('MODEL3D_PART_SPLIT', split_part, 'head', None),
            ('MODEL3D_PART_SPLIT', split_part, 'head', {'a': list(range(12))}),
            ('MODEL3D_PART_SPLIT', split_part, 'head', {'a': 3, 'b': half}),
            ('MODEL3D_PART_SPLIT', split_part, 'head', {'a': list(range(12)), 'b': []}),
            ('MODEL3D_PART_SPLIT', split_part, 'head', {'a': half, 'b': half}),
            ('MODEL3D_PART_SPLIT', split_part, 'head', {'a': half, 'b': [6, 7, 8, 9, 10]}),
            ('MODEL3D_PART_SPLIT', split_part, 'head', {'a': half, 'b': [6, 7, 8, 9, 10, 11, 12]}),
            ('MODEL3D_PART_SPLIT', split_part, 'head', {'a': half, 'b': [6, 7, 8, 9, 10, '11']}),
            ('MODEL3D_PART_SPLIT', split_part, 'head', {'a': [0, True, 2, 3, 4, 5], 'b': [6, 7, 8, 9, 10, 11]}),
            ('MODEL3D_PART_ID', split_part, 'head', {'a': half, 'hat': [6, 7, 8, 9, 10, 11]}),
            ('MODEL3D_PART_SELECTION', combine_parts, ['head'], 'new'),
            ('MODEL3D_PART_COMBINE', combine_parts, ['head', 'body'], 'new'),
            ('MODEL3D_PART_MATERIAL', change_material, 'head', 'red'),
            ('RIG_MATERIAL', change_material, 'head', {'pbrMetallicRoughness': {'baseColorFactor': [2, 0, 0, 1]}}),
            ('RIG_TEXTURE_REFERENCE', change_material, 'head', textured),
            ('MODEL3D_PART', change_material, 'head', {'extras': {1.5, 2.5}}),
            ('MODEL3D_PART_NUMBERS', label_part, 'head', dict(pivot=[0, 0])),
        ]
        for code, call, *args in cases:
            options = args.pop() if isinstance(args[-1], dict) and call is not split_part and call is not change_material else {}
            with self.subTest(call=call.__name__, args=str(args)[:80], options=options):
                self.refuses(code, call, asset, *args, **options)
        self.refuses('MODEL3D_PART_SPLIT', split_part, two, 'hat', {'a': [0], 'b': [1]})
        self.refuses('MODEL3D_PART_SPLIT', split_part, group_parts(asset, 'empty', ['body']), 'empty', {'a': [0], 'b': [1]})
        self.refuses('MODEL3D_PART_ID', combine_parts, apart, ['head', 'hat'], 'body')
        self.refuses('MODEL3D_PART_COMBINE', combine_parts, set_visibility(apart, 'hat', False), ['head', 'hat'], 'new')
        self.refuses('MODEL3D_PART_COMBINE', combine_parts, group_parts(apart, 'empty', ['hat'], parent='body'), ['head', 'empty'], 'new')
        self.refuses('MODEL3D_PART_COMBINE', combine_parts, striped, ['head', 'hat'], 'new')
        self.refuses('MODEL3D_PART_COMBINE', combine_parts, other, ['head', 'hat'], 'new')
        self.refuses('MODEL3D_PART_MATERIAL', change_material, group_parts(asset, 'empty', ['body']), 'empty', RED)

    def test_combine_refuses_different_morph_data(self):
        for name, other in {
            'targets': triangle('b', morphs={}, morph_defaults={}),
            'kinds': triangle('b', morphs={'smile': {'POSITION': np.zeros((3, 3))}}),
            'defaults': triangle('b', morph_defaults={}),
        }.items():
            with self.subTest(name):
                asset = create_asset(Geometry([triangle('a'), other], materials=[{}]))
                self.refuses('MODEL3D_PART_COMBINE', combine_parts, asset, ['a', 'b'], 'new')

    def test_create_refuses_what_is_not_native_geometry(self):
        good = Geometry([triangle()], materials=[{}])
        for code, geometry, options in [
            ('MODEL3D_PART_GEOMETRY', None, {}), ('MODEL3D_PART_GEOMETRY', Geometry(None), {}),
            ('MODEL3D_PART_GEOMETRY', Geometry(['no']), {}), ('RIG_GEOMETRY', Geometry([]), {}),
            ('MODEL3D_PART_GEOMETRY', Geometry([triangle(attributes=None)], materials=[{}]), {}),
            ('MODEL3D_PART', good, dict(asset_id='no spaces')), ('MODEL3D_PART', good, dict(fixture='yes')),
            ('MODEL3D_PART_EVIDENCE', good, dict(evidence=b'file')), ('MODEL3D_PART_EVIDENCE', good, dict(evidence=None)),
        ]:
            with self.subTest(code=code, options=options):
                self.refuses(code, create_asset, geometry, **options)

    def test_a_mesh_that_cannot_be_moved_is_refused_at_once(self):
        flat = triangle('flat')
        flat.attributes['NORMAL'][1] = 0
        self.assertEqual(self.refuses('MODEL3D_PART_GEOMETRY', create_asset, Geometry([triangle(), flat], materials=[{}])).report['asset'], 'flat')
        self.refuses('MODEL3D_PART_GEOMETRY', replace_part, self.asset, 'hat', [flat])

    def test_a_deep_tree_is_refused_at_the_limit(self):
        meshes = [triangle(f'p{index}') for index in range(130)]
        asset = create_asset(Geometry(meshes, materials=[{}]))
        for index in range(1, 128):
            asset.parts[f'p{index}']['parent'] = f'p{index - 1}'
        validate_asset(asset)
        self.refuses('MODEL3D_PART_HIERARCHY', reparent_part, asset, 'p128', 'p127')
        # The same tree, met from the other end.
        turned = deepcopy(asset)
        turned.parts = dict(reversed(turned.parts.items()))
        validate_asset(turned)
        self.refuses('MODEL3D_PART_HIERARCHY', reparent_part, turned, 'p128', 'p127')
        # The limit holds for what the matrices add up to as well.
        for index in range(1, 128):
            asset.parts[f'p{index}']['matrix'] = np.diag([1000., 1000, 1000, 1]).tolist()
        self.assertEqual(self.refuses('MODEL3D_PART_NUMBERS', validate_asset, asset).report['asset'], 'p34')

    def test_limits_name_what_is_too_large(self):
        with patch.object(semantic, 'MAX_PARTS', 3):
            validate_asset(self.asset)
            self.refuses('MODEL3D_PART_LIMIT', group_parts, self.asset, 'new', ['body'])
        points = [dict(id=f'a{index}', point=[0, 0, 0], target=None) for index in range(129)]
        label_part(self.asset, 'head', attachments=points[:128])
        self.refuses('MODEL3D_PART', label_part, self.asset, 'head', attachments=points)
        with patch.object(semantic, 'MAX_EVIDENCE_BYTES', 5):
            geometry = self.asset.geometry
            create_asset(geometry, evidence=[b'ab', b'cde'])
            error = self.refuses('MODEL3D_PART_LIMIT', create_asset, geometry, evidence=[b'ab', b'cdef'])
            self.assertEqual((error.report['expected'], error.report['observed']), (5, 6))

    def damaged(self):
        """Yield the error code, a name and a model with one thing wrong."""
        asset = label_part(self.asset, 'head', attachments=[dict(id='crown', point=[0, 0, 0], target='hat')])
        head = lambda model: model.parts['head']
        crown = lambda model: head(model)['attachments'][0]
        part = {name: dict(change) for name, change in {
            'meshes': dict(unknown=['arm'], text='head', number=[3], nested=[['head']]), 'evidence': dict(unknown=['a' * 64], none=None),
            'visible': dict(number=1), 'semantic': dict(empty='', long='x' * 129, newline='a\nb', surrogate='\ud800', none=None),
            'side': dict(other='up', nested=['left']), 'attachments': dict(none=None, text='a', entry=[3]),
        }.items()}
        for field, values in part.items():
            for name, value in values.items():
                yield 'MODEL3D_PART', f'{field} {name}', self.with_change(asset, lambda m: head(m).update({field: value}))
        for name, value in dict(id='a b', target='arm', extra=1).items():
            yield 'MODEL3D_PART', 'attachment ' + name, self.with_change(asset, lambda m: crown(m).update({name: value}))
        yield 'MODEL3D_PART', 'attachment target list', self.with_change(asset, lambda m: crown(m).update(target=['hat']))
        yield 'MODEL3D_PART', 'attachment twice', self.with_change(asset, lambda m: head(m)['attachments'].append(crown(m)))
        yield 'MODEL3D_PART', 'part without a field', self.with_change(asset, lambda m: head(m).pop('side'))
        yield 'MODEL3D_PART', 'part with another field', self.with_change(asset, lambda m: head(m).update(review='approved'))
        yield 'MODEL3D_PART', 'part is no object', self.with_change(asset, lambda m: m.parts.update(head=3))
        yield 'MODEL3D_PART', 'mesh without a part', self.with_change(asset, lambda m: head(m).update(meshes=[]))
        yield 'MODEL3D_PART', 'mesh in two parts', self.with_change(asset, lambda m: head(m).update(meshes=['head', 'hat']))
        yield 'MODEL3D_PART', 'mesh in place of another', self.with_change(asset, lambda m: head(m).update(meshes=['hat']))
        yield 'MODEL3D_PART', 'number from numpy', self.with_change(asset, lambda m: head(m)['pivot'].__setitem__(0, np.float32(1)))
        yield 'MODEL3D_PART', 'version', self.with_change(asset, lambda m: setattr(m, 'version', 0))
        yield 'MODEL3D_PART', 'version is true', self.with_change(asset, lambda m: setattr(m, 'version', True))
        yield 'MODEL3D_PART', 'id', self.with_change(asset, lambda m: setattr(m, 'id', 'a b'))
        yield 'MODEL3D_PART', 'fixture', self.with_change(asset, lambda m: setattr(m, 'fixture', None))
        yield 'MODEL3D_PART_ID', 'name', self.with_change(self.asset, lambda m: m.parts.update({'a b': m.parts.pop('hat')}))
        for name, value in dict(short=[0, 0], none=None, text=['0', 0, 0], infinite=[float('inf'), 0, 0], huge=[10**400, 0, 0]).items():
            yield 'MODEL3D_PART_NUMBERS', 'pivot ' + name, self.with_change(asset, lambda m: head(m).update(pivot=value))
            yield 'MODEL3D_PART_NUMBERS', 'point ' + name, self.with_change(asset, lambda m: crown(m).update(point=value))
        yield 'MODEL3D_PART_NUMBERS', 'matrix', self.with_change(asset, lambda m: head(m).update(matrix=None))
        yield 'MODEL3D_PART_MATRIX', 'flat matrix', self.with_change(asset, lambda m: head(m)['matrix'].__setitem__(0, [0, 0, 0, 0]))
        for name, value in dict(unknown='arm', number=3, nested=['body']).items():
            yield 'MODEL3D_PART_HIERARCHY', 'parent ' + name, self.with_change(asset, lambda m: head(m).update(parent=value))
        yield 'MODEL3D_PART_HIERARCHY', 'loop', self.with_change(asset, lambda m: m.parts['body'].update(parent='hat'))
        for name, value in dict(none=None, empty={}, list=[]).items():
            yield 'MODEL3D_PART_LIMIT', 'parts ' + name, self.with_change(asset, lambda m: setattr(m, 'parts', value))
        last = lambda model: model.history[-1]
        for name, value in dict(version=99, operation=3, parts='head', created=[3], extra=1).items():
            yield 'MODEL3D_PART_HISTORY', 'history ' + name, self.with_change(asset, lambda m: last(m).update({name: value}))
        yield 'MODEL3D_PART_HISTORY', 'history order', self.with_change(asset, lambda m: m.history.reverse())
        yield 'MODEL3D_PART_HISTORY', 'history version text', self.with_change(asset, lambda m: last(m).update(version='6'))
        yield 'MODEL3D_PART_HISTORY', 'history record', self.with_change(asset, lambda m: m.history.append(3))
        yield 'MODEL3D_PART_HISTORY', 'history is no list', self.with_change(asset, lambda m: setattr(m, 'history', {}))

    @staticmethod
    def with_change(asset, change):
        result = deepcopy(asset)
        change(result)
        return result

    def test_a_damaged_model_is_refused(self):
        for code, name, model in self.damaged():
            with self.subTest(name):
                self.refuses(code, validate_asset, model)
                if name != 'fixture':
                    self.refuses(code, transform_part, model, 'body', np.eye(4))
        self.refuses('MODEL3D_PART', validate_asset, None)
        for evidence in (None, {'a' * 64: b'x'}, {hashlib.sha256(b'x').hexdigest(): 'x'}):
            self.refuses('MODEL3D_PART_EVIDENCE', validate_asset, SemanticAsset(self.asset.geometry, self.asset.parts, evidence=evidence))
        marked = deepcopy(self.asset)
        marked.geometry.meshes[0].fixture = True
        self.refuses('MODEL3D_PART_FIXTURE', validate_asset, marked)


class SnapshotTests(PartsTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def rich(self):
        geometry = Geometry([triangle('a'), triangle('b', material=1)],
                            [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}, RED],
                            [TextureImage('one', 'image/png', png('red'))], [{'source': 0, 'sampler': 0}], [{'wrapS': 33071}],
                            ['KHR_texture_transform'])
        asset = create_asset(geometry, asset_id='rich', evidence=[b'first', b'second'], fixture=True)
        asset = label_part(asset, 'a', semantic='Tür', side='left', pivot=[.1, 0, 10**30],
                           attachments=[dict(id='hinge', point=[0, 10**30, .3], target='b')])
        return set_visibility(reparent_part(asset, 'b', 'a'), 'b', False)

    def test_a_saved_revision_loads_as_the_same_model(self):
        asset = self.rich()
        receipt = save_asset(asset, self.root / 'new/r1')
        self.assertEqual({key: receipt[key] for key in ('id', 'version')}, dict(id='rich', version=4))
        self.assertEqual(receipt['sha256'], read_json(self.root / 'new/r1/semantic.json')['sha256'])
        loaded = load_asset(str(self.root / 'new/r1'))
        self.assertEqual(part_signatures(loaded), part_signatures(asset))
        for name in ('id', 'version', 'parts', 'history', 'evidence', 'fixture'):
            self.assertEqual(getattr(loaded, name), getattr(asset, name), name)
        for name in ('materials', 'images', 'textures', 'samplers', 'extensions_used'):
            self.assertEqual(getattr(loaded.geometry, name), getattr(asset.geometry, name), name)
        self.assertTrue(all(mesh.fixture for mesh in loaded.geometry.meshes))
        self.assertEqual([path.name for path in (self.root / 'new').iterdir()], ['r1'])
        save_asset(transform_part(loaded, 'a', move(1)), self.root / 'new/r2')
        self.assertEqual(load_asset(self.root / 'new/r1').version, 4)
        self.assertEqual(load_asset(self.root / 'new/r2').version, 5)

    def test_a_large_original_file_can_be_saved(self):
        original = bytes(33 * 1024**2)
        save_asset(create_asset(Geometry([triangle()], materials=[{}]), evidence=[original]), self.root / 'r1')
        self.assertEqual(list(load_asset(self.root / 'r1').evidence.values()), [original])
        with patch.object(semantic_io, 'MAX_EVIDENCE_BYTES', len(original)):
            load_asset(self.root / 'r1')
        with patch.object(semantic_io, 'MAX_EVIDENCE_BYTES', len(original) - 1):
            self.refuses('MODEL3D_SEMANTIC_LIMIT', load_asset, self.root / 'r1')

    def test_an_existing_destination_is_never_touched(self):
        asset = figure()
        (self.root / 'taken').mkdir()
        (self.root / 'file').write_bytes(b'mine')
        for name in ('taken', 'file'):
            self.refuses('MODEL3D_SEMANTIC_EXISTS', save_asset, asset, self.root / name)
        self.refuses('MODEL3D_SEMANTIC_IO', save_asset, asset, self.root / 'file/below')
        publish = semantic_io._rename_no_replace

        def race(stage, destination):
            destination.mkdir()
            (destination / 'other').write_bytes(b'theirs')
            publish(stage, destination)
        with patch.object(semantic_io, '_rename_no_replace', race):
            self.refuses('MODEL3D_SEMANTIC_EXISTS', save_asset, asset, self.root / 'raced')
        self.assertEqual((self.root / 'raced/other').read_bytes(), b'theirs')
        self.assertEqual((self.root / 'file').read_bytes(), b'mine')
        self.assertEqual(sorted(path.name for path in self.root.iterdir()), ['file', 'raced', 'taken'])

    def test_a_save_that_would_change_the_model_is_not_published(self):
        def drift(root, geometry):
            geometry = deepcopy(geometry)
            geometry.meshes[0].positions[0, 0] += 1e-9
            return semantic_io_save(root, geometry)
        semantic_io_save = semantic_io.save_geometry
        with patch.object(semantic_io, 'save_geometry', drift):
            self.refuses('MODEL3D_SEMANTIC_ROUNDTRIP', save_asset, figure(), self.root / 'r1')
        self.assertEqual(list(self.root.iterdir()), [])

    def test_any_changed_file_is_noticed(self):
        save_asset(self.rich(), self.root / 'r1')
        files = [path for path in (self.root / 'r1').rglob('*') if path.is_file()]
        self.assertEqual(len(files), 4)
        for path in files:
            original = path.read_bytes()
            changed = bytearray(original)
            changed[len(changed) // 2] ^= 1
            for name, data in dict(changed=bytes(changed), longer=original + b' ', shorter=original[:-1], empty=b'').items():
                path.write_bytes(data)
                with self.subTest(file=path.suffix, change=name):
                    if path.name == 'semantic.json' and name in ('longer', 'shorter'):
                        load_asset(self.root / 'r1')  # Only the final line break differs.
                    else:
                        with self.assertRaises(RigError):
                            load_asset(self.root / 'r1')
            path.unlink()
            with self.subTest(file=path.suffix, change='missing'), self.assertRaises(RigError):
                load_asset(self.root / 'r1')
            path.write_bytes(original)
        load_asset(self.root / 'r1')

    def test_a_missing_or_foreign_folder_is_explained_without_its_path(self):
        (self.root / 'empty').mkdir()
        (self.root / 'file').write_bytes(b'')
        for name in ('missing', 'file'):
            error = self.refuses('MODEL3D_SEMANTIC_MISSING', load_asset, self.root / name)
            self.assertNotIn(str(self.root), str(error.report))
        self.assertNotIn(str(self.root), str(self.refuses('RIG_MISSING_ASSET', load_asset, self.root / 'empty').report))
        self.assertNotIn(str(self.root), str(self.refuses('MODEL3D_SEMANTIC_EXISTS', save_asset, figure(), self.root / 'empty').report))

    def test_a_manifest_with_a_valid_hash_is_still_checked(self):
        save_asset(self.rich(), self.root / 'r1')
        path = self.root / 'r1/semantic.json'
        original = read_json(path)
        (self.root / 'r1/evidence/secret.bin').write_bytes(b'secret')
        digest = original['evidence'][0]

        def check(code, change):
            manifest = deepcopy(original)
            change(manifest)
            manifest['sha256'] = object_hash({key: value for key, value in manifest.items() if key != 'sha256'})
            atomic_json(path, manifest)
            self.refuses(code, load_asset, self.root / 'r1')
        schema = 'MODEL3D_SEMANTIC_SCHEMA'
        for name, code, change in [
            ('kind', schema, lambda m: m.update(kind='rig')), ('newer', schema, lambda m: m.update(schema_version=2)),
            ('true', schema, lambda m: m.update(schema_version=True)), ('more', schema, lambda m: m.update(poses={})),
            ('less', schema, lambda m: m.pop('fixture')), ('evidence type', schema, lambda m: m.update(evidence={})),
            ('evidence path', schema, lambda m: m.update(evidence=['../evidence/secret'])),
            ('evidence number', schema, lambda m: m.update(evidence=[3])),
            ('evidence dropped', 'MODEL3D_PART', lambda m: m.update(evidence=[digest])),
            ('geometry', 'RIG_SCHEMA', lambda m: m.update(geometry=None)),
            ('geometry count', 'RIG_GEOMETRY', lambda m: m['geometry'].update(vertices=7)),
            ('fixture', 'MODEL3D_PART', lambda m: m.update(fixture=1)),
            ('part', 'MODEL3D_PART', lambda m: m['parts']['a'].update(side='up')),
            ('parts', 'MODEL3D_PART_LIMIT', lambda m: m.update(parts=[])),
            ('history', 'MODEL3D_PART_HISTORY', lambda m: m.update(history=None)),
        ]:
            with self.subTest(name):
                check(code, change)
        atomic_json(path, [])
        self.refuses(schema, load_asset, self.root / 'r1')
        atomic_json(path, {**original, 'version': 9})
        self.refuses('MODEL3D_SEMANTIC_HASH', load_asset, self.root / 'r1')

    def test_damaged_geometry_metadata_is_refused(self):
        with patch.object(semantic_io, 'load_geometry', side_effect=KeyError('meshes')):
            self.refuses('MODEL3D_SEMANTIC_GEOMETRY', save_asset, figure(), self.root / 'r1')


if __name__ == '__main__':
    unittest.main()
