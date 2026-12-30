"""Real glTF vector transforms checked against independent literal expectations."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from rig_gltf import GltfBuilder, export_geometry, node_matrix, read_gltf, scene_graph
from rig_contracts import merge_limits
from rig_import import (_consistent_bind_shapes, _preserves_morph_winding, _scale_noise_ancestors,
                        load_character_model)
from rig_jobs import create_run
from rig_errors import RigError, sha256
from rig_math import axis_angle, decompose, qmatrix
from rig_skeleton import evaluate_fk
from rig_animation import evaluate_track

ROOT = Path(__file__).resolve().parents[1]
# The local scale Blender wrote for the left thigh of the committed humanoid sample.
BLENDER_SCALE = [1.0000014305114746, 1., 1.0000234842300415]


class RigImportTransformTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def source(self, extension, *, reflected=False, handedness=1., morph=False, normals=True, zero_tangent=False, multiple=False):
        builder = GltfBuilder()
        builder.json['asset']['extras'] = {'hatchSource': {'fixture': True}}
        positions = [[0, 0, 0], [1, 1, 0], [0, 0, 1]]
        normal = np.array([1, -1, 0.])/np.sqrt(2)
        tangent = np.array([0, 0, 0.]) if zero_tangent else np.array([1, 1, 0.])/np.sqrt(2)
        attrs = {'POSITION': builder.accessor(positions, 'VEC3', bounds=True),
                 'TANGENT': builder.accessor(np.tile([*tangent, handedness], (3, 1)), 'VEC4'),
                 'TEXCOORD_0': builder.accessor([[0, 0], [1, 0], [0, 1]], 'VEC2')}
        if normals:
            attrs['NORMAL'] = builder.accessor(np.tile(normal, (3, 1)), 'VEC3')
        primitive = {'attributes': attrs, 'indices': builder.accessor([0, 1, 2], 'SCALAR', 5123)}
        mesh = {'primitives': [primitive]}
        if morph:
            primitive['targets'] = [{
                'POSITION': builder.accessor(np.tile([0, 0, .2], (3, 1)), 'VEC3'),
                'NORMAL': builder.accessor(np.tile([.15, 0, .1], (3, 1)), 'VEC3'),
                'TANGENT': builder.accessor(np.tile([0, 0, .25], (3, 1)), 'VEC3')}]
            mesh.update(weights=[.35], extras={'targetNames': ['bend']})
            if multiple:
                primitive['targets'].append({
                    'POSITION': builder.accessor(np.tile([0, .1, 0], (3, 1)), 'VEC3'),
                    'NORMAL': builder.accessor(np.tile([0, .05, 0], (3, 1)), 'VEC3'),
                    'TANGENT': builder.accessor(np.tile([.1, 0, 0], (3, 1)), 'VEC3')})
                mesh.update(weights=[.35, -.2], extras={'targetNames': ['bend', 'twist']})
        builder.json['meshes'] = [mesh]
        builder.json['nodes'] = [{'mesh': 0, 'scale': [-2 if reflected else 2, 1, .5]}]
        builder.json['scenes'] = [{'nodes': [0]}]
        path = self.root/('reflected' if reflected else 'scaled')
        path = path.with_suffix('.'+extension)
        builder.write(path)
        return path

    def test_nonuniform_transform_preserves_orthogonal_tangent_frame_and_source(self):
        for extension in ('glb', 'gltf'):
            for reflected in (False, True):
                for handedness in (-1., 1.):
                    with self.subTest(extension=extension, reflected=reflected, handedness=handedness):
                        path = self.source(extension, reflected=reflected, handedness=handedness)
                        before = path.read_bytes()
                        imported = load_character_model(path)
                        mesh = imported.geometry.meshes[0]
                        # Independent geometric vectors: transformed triangle U edge and normal.
                        sign = -1 if reflected else 1
                        expected_t = np.array([sign*2, 1, 0])/np.sqrt(5)
                        expected_n = np.array([sign, -2, 0])/np.sqrt(5)
                        np.testing.assert_allclose(mesh.attributes['TANGENT'][:, :3], np.tile(expected_t, (3, 1)), atol=1e-7)
                        np.testing.assert_allclose(mesh.attributes['NORMAL'], np.tile(expected_n, (3, 1)), atol=1e-7)
                        self.assertLess(abs(np.dot(mesh.attributes['NORMAL'][0], mesh.attributes['TANGENT'][0, :3])), 1e-7)
                        np.testing.assert_array_equal(mesh.attributes['TANGENT'][:, 3], np.full(3, sign*handedness))
                        face = mesh.positions[mesh.triangles[0]]
                        face_normal = np.cross(face[1]-face[0], face[2]-face[0])
                        self.assertGreater(np.dot(face_normal, expected_n), 0)
                        np.testing.assert_array_equal(mesh.attributes['TEXCOORD_0'], [[0, 0], [1, 0], [0, 1]])
                        self.assertEqual(path.read_bytes(), before)
                        # Re-encode baked geometry and decode without a transform: basis survives.
                        out = self.root/'baked.glb'
                        export_geometry(imported.geometry, out)
                        again = load_character_model(out).geometry.meshes[0]
                        np.testing.assert_allclose(again.attributes['TANGENT'], mesh.attributes['TANGENT'], atol=1e-7)

    def test_direction_morphs_preserve_weighted_transformed_vectors(self):
        for extension in ('glb', 'gltf'):
            for reflected in (False, True):
                with self.subTest(extension=extension, reflected=reflected):
                    path = self.source(extension, reflected=reflected, morph=True)
                    mesh = load_character_model(path).geometry.meshes[0]
                    sign = -1 if reflected else 1
                    for weight in (-.5, 0., .35, 1., 2.):
                        # Literal transformed components, calculated without importer helpers.
                        n = np.array([sign*(1/np.sqrt(2)+weight*.15)/2, -1/np.sqrt(2), weight*.2])
                        t = np.array([sign*np.sqrt(2), 1/np.sqrt(2), weight*.125])
                        for semantic, expected in (('NORMAL', n), ('TANGENT', t)):
                            actual = mesh.attributes[semantic][0, :3]+weight*mesh.morphs['bend'][semantic][0]
                            np.testing.assert_allclose(actual/np.linalg.norm(actual), expected/np.linalg.norm(expected), atol=1e-7)
                    np.testing.assert_allclose(mesh.morphs['bend']['POSITION'], np.tile([0, 0, .1], (3, 1)), atol=1e-7)
                    self.assertEqual(mesh.morph_defaults, {'bend': .35})

    def test_saved_run_keeps_exact_original_source_bytes(self):
        path = self.source('gltf', reflected=True, morph=True)
        original = sha256(path)
        rig = create_run(path, self.root/'run', identifier='scaled-fixture', fixture=True)
        self.assertEqual(rig.manifest['source']['sha256'], original)
        self.assertEqual(sha256(rig.root/rig.manifest['source']['path']), original)
        expected = np.array([-2, 1, 0])/np.sqrt(5)
        np.testing.assert_allclose(rig.geometry.meshes[0].attributes['TANGENT'][0, :3], expected, atol=1e-7)

    def test_tangents_without_normals_still_transform_as_directions(self):
        path = self.source('glb', normals=False)
        mesh = load_character_model(path).geometry.meshes[0]
        self.assertNotIn('NORMAL', mesh.attributes)
        np.testing.assert_allclose(mesh.attributes['TANGENT'][0], [2/np.sqrt(5), 1/np.sqrt(5), 0, 1], atol=1e-7)

    def test_invalid_direction_inputs_fail_without_changing_originals(self):
        for kwargs, code in (({'zero_tangent': True}, 'RIG_ATTRIBUTE'),
                             ({'normals': False, 'morph': True}, 'RIG_MORPH_ATTRIBUTE')):
            with self.subTest(kwargs=kwargs):
                path = self.source('gltf', **kwargs)
                original = path.read_bytes()
                with self.assertRaises(RigError) as caught:
                    load_character_model(path)
                self.assertEqual(caught.exception.report['code'], code)
                self.assertEqual(original, path.read_bytes())

    def test_multiple_weighted_direction_morphs_keep_linear_composition(self):
        path = self.source('glb', reflected=True, morph=True, multiple=True)
        mesh = load_character_model(path).geometry.meshes[0]
        for first, second in ((.35, -.2), (1., 1.), (-.5, 2.)):
            expected_n = np.array([-(1/np.sqrt(2)+first*.15)/2,
                                   -1/np.sqrt(2)+second*.05, first*.2])
            expected_t = np.array([-np.sqrt(2)-second*.2, 1/np.sqrt(2), first*.125])
            for semantic, expected in (('NORMAL', expected_n), ('TANGENT', expected_t)):
                actual = (mesh.attributes[semantic][0, :3]
                          +first*mesh.morphs['bend'][semantic][0]
                          +second*mesh.morphs['twist'][semantic][0])
                np.testing.assert_allclose(actual/np.linalg.norm(actual),
                                           expected/np.linalg.norm(expected), atol=1e-7)


def read_document(path):
    data = path.read_bytes()
    return json.loads(data[20:20+int.from_bytes(data[12:16], 'little')])


class RigBindShapeScaleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def perturb(self, path, delta):
        import struct
        data = bytearray(path.read_bytes())
        doc = read_document(path)
        accessor = doc['accessors'][doc['skins'][0]['inverseBindMatrices']]
        view = doc['bufferViews'][accessor['bufferView']]
        self.assertEqual(view['buffer'], 0)
        stride = view.get('byteStride', 64)
        start = 20 + int.from_bytes(data[12:16], 'little') + 8
        offset = start + view.get('byteOffset', 0) + accessor.get('byteOffset', 0) + stride + 12*4
        value = struct.unpack_from('<f', data, offset)[0]
        struct.pack_into('<f', data, offset, value + delta)
        out = self.root/'perturbed.glb'
        out.write_bytes(data)
        return out

    def test_roundtrip_exports_and_changed_inverse_binds_at_each_scale(self):
        for name in ('humanoid', 'quadruped', 'robotic', 'winged-creature'):
            source = ROOT/'examples/rig-3d'/name/'exports/character.roundtrip.glb'
            changed = self.perturb(source, .1)
            for scale in (.01, 1, 100, 1000):
                with self.subTest(name=name, scale=scale):
                    if name != 'robotic' and scale >= 100:
                        # The existing animation repair has a fixed meter displacement limit.
                        with self.assertRaises(RigError) as repair:
                            load_character_model(source, scale=scale)
                        self.assertEqual(repair.exception.report['code'], 'RIG_SHEAR')
                        self.assertIn('joint displacement limit', str(repair.exception))
                    else:
                        self.assertIsNotNone(load_character_model(source, scale=scale).skeleton)
                    with self.assertRaises(RigError) as caught:
                        load_character_model(changed, scale=scale)
                    self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_zero_extent_has_no_absolute_translation_allowance(self):
        shapes = np.array([np.eye(4), np.eye(4)])
        worlds = [np.eye(4), np.eye(4)]
        positions = np.zeros((3, 3))
        self.assertTrue(_consistent_bind_shapes(shapes, worlds, positions))
        shapes[1, 0, 3] = 1e-12
        self.assertFalse(_consistent_bind_shapes(shapes, worlds, positions))

    def synthetic(self, size, offset, delta=0, linear=0, *, x_scale=1, y_delta=0, child_x=None,
                  y_columns=None, child_weight=1, vertices=None, x_shear=0, morphs=(), animation=None,
                  child_scale=1, child_y=None, interpolation='LINEAR', root_rotation=None,
                  root_y=0, root_scale=1):
        builder = GltfBuilder()
        positions = builder.accessor(vertices or [[0, 0, 0], [size, 0, 0], [0, size, 0]], 'VEC3', bounds=True)
        joints = builder.accessor([[0, 0, 0, 0]]*2 + [[0, 1, 0, 0]], 'VEC4', 5123)
        weights = builder.accessor([[1, 0, 0, 0]]*2 + [[1-child_weight, child_weight, 0, 0]], 'VEC4')
        inverse = [np.eye(4), np.eye(4)]
        child = [0, size, 0] if child_x is None else [child_x, 0, 0]
        if child_y is not None:
            child[1] = child_y
        for matrix in inverse:
            matrix[0, 0] = x_scale / root_scale
            if child_x is not None:
                matrix[0, 3] = -offset
        inverse[1][:3, 3] -= child
        inverse[1][1, 3] += delta
        inverse[1][1, 1] += y_delta
        inverse[1][0, 0] /= child_scale
        inverse[1][0, 0] += linear
        inverse[1][1, 0] += x_shear
        if y_columns is not None:
            for matrix, column in zip(inverse, y_columns):
                matrix[:3, 1] = column
        builder.json.update(meshes=[dict(primitives=[dict(attributes=dict(POSITION=positions, JOINTS_0=joints, WEIGHTS_0=weights))])],
                            nodes=[dict(translation=[offset, root_y, 0], scale=[root_scale, 1, 1], children=[1]),
                                   dict(translation=child, scale=[child_scale, 1, 1]), dict(mesh=0, skin=0)],
                            skins=[dict(joints=[0, 1], inverseBindMatrices=builder.accessor(inverse, 'MAT4'))],
                            scenes=[dict(nodes=[0, 2])])
        if root_rotation is not None:
            builder.json['nodes'][0]['rotation'] = root_rotation
        if morphs:
            mesh = builder.json['meshes'][0]
            mesh['primitives'][0]['targets'] = [
                dict(POSITION=builder.accessor(values, 'VEC3', bounds=True)) for values, _ in morphs]
            mesh['weights'] = [weight for _, weight in morphs]
        if animation:
            times = builder.accessor([0, 1], 'SCALAR', bounds=True)
            samplers, channels = [], []
            tracks = animation if isinstance(animation, list) else [animation]
            for node, target, values in tracks:
                kind = 'SCALAR' if target == 'weights' else 'VEC4' if target == 'rotation' else 'VEC3'
                output = builder.accessor(values, kind)
                channels.append(dict(sampler=len(samplers), target=dict(node=node, path=target)))
                samplers.append(dict(input=times, output=output, interpolation=interpolation))
            builder.json['animations'] = [dict(samplers=samplers, channels=channels)]
        path = self.root/'synthetic.glb'
        builder.write(path)
        return path

    def test_morph_parallel_bind_shift_preserves_shared_zero(self):
        # Rounding -.1 shifts the tip along the base. Both normals are
        # (0, 0, 1-w), including the shared collapse at weight one.
        lower = [[0, 0, 0]]*2 + [[0, -1, 0]]
        path = self.synthetic(1, 0, child_x=.1, morphs=[(lower, 0)])
        self.assertIsNotNone(load_character_model(path).skeleton)

    def test_morph_narrow_crossing_between_keys(self):
        # Near weight 4/3 the two tip heights have opposite signs for
        # less than 3e-9 of the weight range.
        lower = [[0, 0, 0]]*2 + [[0, -.75, 0]]
        path = self.synthetic(1, 0, child_y=.17, morphs=[(lower, 0)],
                              animation=(2, 'weights', [0, 2]))
        with self.assertRaises(RigError) as caught:
            load_character_model(path)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_common_rotation_keeps_direction_with_rounded_weights(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1e-5, 0]]
        turn = axis_angle([1, 0, 0], np.pi/2).tolist()
        for offset in (0, 1024, 2**24):
            with self.subTest(offset=offset):
                path = self.synthetic(1, offset, child_x=0, child_y=.1, child_weight=.9,
                                      vertices=vertices,
                                      animation=(0, 'rotation', [[0, 0, 0, 1], turn]))
                self.assertTrue(load_character_model(path).clips)

    def test_common_rotation_can_move_offset_across_base(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1e-5, 0]]
        # The tip has slightly less total mass. In the rotating frame
        # its offset can either increase the height or reverse the face.
        for sign in (1, -1):
            turn = axis_angle([0, 0, 1], sign*np.pi/2).tolist()
            path = self.synthetic(1, 1024, child_x=0, child_y=.1, child_weight=.9,
                                  vertices=vertices,
                                  animation=(0, 'rotation', [[0, 0, 0, 1], turn]))
            if sign > 0:
                self.assertTrue(load_character_model(path).clips)
            else:
                with self.assertRaises(RigError) as caught:
                    load_character_model(path)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_rotating_root_scales_error_in_rest_axes(self):
        turn = axis_angle([1, 0, 0], np.pi/2).tolist()
        for end in ([1000, 1, 1], [1, 1000, 1]):
            tracks = [(0, 'rotation', [[0, 0, 0, 1], turn]),
                      (0, 'scale', [[1, 1, 1], end])]
            path = self.synthetic(1, 0, child_y=10.1, animation=tracks)
            if end[0] == 1000:
                self.assertTrue(load_character_model(path).clips)
            else:
                with self.assertRaises(RigError) as caught:
                    load_character_model(path)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_common_translation_keeps_direction_with_rounded_weights(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1e-5, 0]]
        for offset in (0, 1024):
            with self.subTest(offset=offset):
                path = self.synthetic(1, offset, child_x=0, child_y=.1, child_weight=.9,
                                      vertices=vertices,
                                      animation=(0, 'translation', [[offset, 0, 0], [offset+1, 0, 0]]))
                load_character_model(path)

    def test_parallel_morphs_with_common_root_motion(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, .001, 0]]
        parallel = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
        for offset in (0, 1024):
            with self.subTest(offset=offset):
                path = self.synthetic(1, offset, child_x=0, child_y=.1, vertices=vertices,
                                      morphs=[(parallel, 0), (parallel, 0)],
                                      animation=(0, 'translation', [[offset, 0, 0], [offset+1, 0, 0]]))
                load_character_model(path)

    def test_morph_subdivision_batch_respects_memory_and_count(self):
        count, targets, budget = 200, 8, 500000
        baked = np.tile([[0., 0, 0], [1, 0, 0], [0, .1, 0]], (count, 1))
        triangles = np.arange(3*count).reshape(-1, 3)
        shifts = np.zeros_like(baked)
        shifts[2::3, 1] = 1e-8
        delta = np.zeros_like(baked)
        delta[2::3, 2] = 1
        morphs = [(delta, np.zeros_like(delta)) for _ in range(targets)]
        with patch('rig_import._edge_agreement', return_value=False) as check:
            self.assertFalse(_preserves_morph_winding(triangles, baked, shifts, morphs, budget))
        self.assertTrue(check.called)
        self.assertLessEqual(check.call_args.args[0].shape[2], budget // (512*21*(targets+1)))

    def test_geometry_limits_precede_bind_subdivision(self):
        delta = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
        path = self.synthetic(1, 0, child_y=.1, morphs=[(delta, 0), (delta, 0)])
        with patch('rig_import._consistent_bind_shapes') as check:
            with self.assertRaises(RigError) as caught:
                load_character_model(path, limits=merge_limits({'morphs': 1}))
        self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT_MORPHS')
        check.assert_not_called()

    def test_weighted_rest_and_morph_normals(self):
        vertices = [[0, 0, 0], [1000, 0, 0], [0, 5e-7, 0]]
        # The tip's two stored weights sum to slightly less than one.
        # Moving all vertices up by 32 then skinning lowers only the tip.
        root, child = np.array([.1, .9], dtype=np.float32).astype(float)
        baked = np.array(vertices, dtype=np.float32).astype(float)
        baked[:, 1] += 32
        source = baked.copy()
        baked[2] *= root + child
        source[2] = root*source[2] + child*(source[2] + [0, 1+float(np.float32(-.999)), 0])

        def normal(points):
            return np.cross(points[1]-points[0], points[2]-points[0])

        self.assertLess(normal(source) @ normal(baked), 0)
        for y, morphs in ((32, ()), (0, [([[0, 32, 0]]*3, 0)])):
            with self.subTest(root_y=y):
                path = self.synthetic(1, 0, .001, child_weight=.9, vertices=vertices,
                                      root_y=y, morphs=morphs)
                with self.assertRaises(RigError) as caught:
                    load_character_model(path)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_parallel_bind_error_under_translation(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, .00001, 0]]
        for motion in (None, (0, 'translation', [[1024, 0, 0], [1025, 0, 0]]),
                       (1, 'translation', [[.1, 0, 0], [1.1, 0, 0]])):
            with self.subTest(motion=motion):
                path = self.synthetic(1, 1024, child_x=.1, vertices=vertices, animation=motion)
                self.assertIsNotNone(load_character_model(path).skeleton)

    def test_rotation_under_stretched_parent(self):
        # Only the Z turn carries the rounded Y residual onto stretched X.
        for axis, angle in (([1, 0, 0], .01), ([0, 0, 1], np.pi/2)):
            with self.subTest(axis=axis):
                keys = [[0, 0, 0, 1], axis_angle(axis, angle).tolist()]
                path = self.synthetic(1, 0, child_y=10.1, root_scale=1000,
                                      animation=(1, 'rotation', keys))
                if axis[0]:
                    self.assertTrue(load_character_model(path).clips)
                else:
                    with self.assertRaises(RigError) as caught:
                        load_character_model(path)
                    self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_fixed_thin_face_can_gain_height_from_bind_rounding(self):
        # The inverse rounds toward zero, adding 1.526e-6 to a 1e-6 height.
        for motion in (None, (0, 'translation', [[0, 0, 0], [1, 0, 0]]),
                       (0, 'scale', [[1, 1, 1], [2, 2, 2]]),
                       (0, 'scale', [[1, 1, 1], [2, 1, 1]]),
                       (0, 'rotation', [[0, 0, 0, 1], [0, 0, 1, 0]])):
            with self.subTest(motion=motion):
                path = self.synthetic(1, 0, child_y=100.1,
                                      vertices=[[0, 0, 0], [1, 0, 0], [0, 1e-6, 0]],
                                      animation=motion)
                self.assertEqual(bool(load_character_model(path).clips), motion is not None)

    def test_root_scale_preserves_proportions_of_nonuniform_rest(self):
        rest, zero = [2, 1, 1], [0, 0, 0]
        # The first cubic handle is negative, but 1 - 4t(1-t)^2 stays positive.
        for mode, keys in (('STEP', [rest, [4, 2, 2]]),
                           ('CUBICSPLINE', [zero, rest, [-8, -4, -4], zero, rest, zero])):
            with self.subTest(mode=mode):
                path = self.synthetic(1, 0, root_scale=2, child_y=100.1, interpolation=mode,
                                      vertices=[[0, 0, 0], [1, 0, 0], [0, 1e-6, 0]],
                                      animation=(0, 'scale', keys))
                self.assertTrue(load_character_model(path).clips)

    def test_root_scale_can_change_normal_agreement_between_uniform_keys(self):
        # At the midpoint only Y doubles, making the negative contribution
        # of the two opposing Y heights outweigh their shared Z height.
        rest, zero = [1, 1, 1], [0, 0, 0]
        keys = [zero, rest, [0, 4, 0], [0, -4, 0], rest, zero]
        path = self.synthetic(1, 0, child_y=100.1, interpolation='CUBICSPLINE',
                              vertices=[[0, 0, 0], [1, 0, 0], [0, -1e-6, 1e-6]],
                              animation=(0, 'scale', keys))
        with self.assertRaises(RigError) as caught:
            load_character_model(path)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_root_scale_with_rounded_weights_can_reverse_thin_face(self):
        # The tip loses about 7.15e-7 from weighting the root translation.
        # Halving the height moves only the baked tip below the base.
        path = self.synthetic(1, 0, root_y=32, child_y=100.1, child_weight=.9,
                              vertices=[[0, 0, 0], [1, 0, 0], [0, 1e-6, 0]],
                              animation=(0, 'scale', [[1, 1, 1], [.5, .5, .5]]))
        with self.assertRaises(RigError) as caught:
            load_character_model(path)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_root_turn_with_rounded_weights_can_reverse_thin_face(self):
        # At a quarter turn the offset lowers the tip in the rotated frame
        # because its stored weights sum to slightly less than one.
        path = self.synthetic(1, -32, child_x=0, child_y=100.1, child_weight=.9,
                              vertices=[[0, 0, 0], [1, 0, 0], [0, 5e-7, 0]],
                              animation=(0, 'rotation', [[0, 0, 0, 1], [0, 0, 1, 0]]))
        with self.assertRaises(RigError) as caught:
            load_character_model(path)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_parallel_tip_morphs_preserve_thin_face_height(self):
        morphs = [([[0, 0, 0]]*2 + [[x, 0, 0]], 0) for x in (1, -1)]
        for height, motion in ((1e-6, None), (2e-6, (1, 'translation', [[0, 100.1, 0]]*2))):
            with self.subTest(motion=motion):
                path = self.synthetic(1, 0, child_y=100.1, morphs=morphs, animation=motion,
                                      vertices=[[0, 0, 0], [1, 0, 0], [0, height, 0]])
                self.assertIsNotNone(load_character_model(path).skeleton)

    def test_two_height_morphs_can_gain_height_from_bind_rounding(self):
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1e-6, 0]]
        # The Y movements leave positive heights at every weight combination.
        # Also exercise normals that tilt slightly away from the Z axis.
        scale = (0, 'scale', [[1, 1, 1], [2, 1, 1]])
        for motion in (None, scale):
            for z in (0, 1e-8):
                with self.subTest(motion=motion, z=z):
                    raise_tip = [[0, 0, 0]]*2 + [[0, 1e-8, z]]
                    path = self.synthetic(1, 0, child_y=100.1, vertices=vertices,
                                          morphs=[(raise_tip, 0)]*2, animation=motion)
                    self.assertIsNotNone(load_character_model(path).skeleton)

    def test_two_morphs_with_only_mixed_normal_change(self):
        # Each shear alone preserves height. Together at unit weights they
        # subtract 1.5e-6 from both signed areas, reversing only the baked face.
        base = [[0, 0, 0], [0, 1.5e-6, 0], [0, 0, 0]]
        tip = [[0, 0, 0], [0, 0, 0], [1, 0, 0]]
        path = self.synthetic(1, 0, child_y=100.1, morphs=[(base, 0), (tip, 0)],
                              vertices=[[0, 0, 0], [1, 0, 0], [0, 1e-6, 0]])
        with self.assertRaises(RigError) as caught:
            load_character_model(path)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_fixed_child_pose_checks_signed_thin_face_normals(self):
        # Rounding the translation key lowers only the baked tip by 1.526e-6.
        for height in (2e-6, 1e-6):
            with self.subTest(height=height):
                path = self.synthetic(1, 0, child_y=100.1,
                                      vertices=[[0, 0, 0], [1, 0, 0], [0, height, 0]],
                                      animation=(1, 'translation', [[0, 100.1, 0]]*2))
                if height == 2e-6:
                    self.assertTrue(load_character_model(path).clips)
                else:
                    with self.assertRaises(RigError) as caught:
                        load_character_model(path)
                    self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_straight_cubic_and_linear_slides_preserve_thin_face(self):
        start, end = [0, .1, 0], [2, .1, 0]
        tangent, zero = [2, 0, 0], [0, 0, 0]
        for mode, keys in (('LINEAR', [start, end]),
                           ('CUBICSPLINE', [zero, start, tangent, tangent, end, zero])):
            with self.subTest(mode=mode):
                path = self.synthetic(1, 0, child_y=.1, interpolation=mode,
                                      vertices=[[0, 0, 0], [1, 0, 0], [0, 1e-5, 0]],
                                      animation=(1, 'translation', keys))
                self.assertTrue(load_character_model(path).clips)

    def test_joint_motion_parallel_slide_preserves_thin_face(self):
        # The float32 inverse of .1 shifts the tip by only 1.49e-9 in Y.
        # Even on a diagonal base the whole slide preserves the altitude.
        for slope in (0, 1):
            with self.subTest(slope=slope):
                path = self.synthetic(1, 0, child_y=.1,
                                      vertices=[[0, 0, 0], [1, slope, 0], [0, .001, 0]],
                                      animation=(1, 'translation', [[0, .1, 0], [2, .1+2*slope, 0]]))
                self.assertTrue(load_character_model(path).clips)

    def test_joint_motion_checks_winding_between_keys(self):
        vertices = [[0, 0, 0], [1000, 0, 0], [0, 1, 0]]
        # At -.7 both faces point down, but on the way only one crosses zero first.
        for end, mode in ((.001, 'LINEAR'), (-.7, 'LINEAR'), (1, 'CUBICSPLINE')):
            with self.subTest(end=end, mode=mode):
                ys = [1, end] if mode == 'LINEAR' else [0, 1, -4, 4, 1, 0]
                path = self.synthetic(1, 0, -.002, vertices=vertices, interpolation=mode,
                                      animation=(1, 'translation', [[0, y, 0] for y in ys]))
                with self.assertRaises(RigError) as caught:
                    load_character_model(path)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')
        for end, mode in ((.003, 'LINEAR'), (-1, 'STEP')):
            path = self.synthetic(1, 0, -.002, vertices=vertices, interpolation=mode,
                                  animation=(1, 'translation', [[0, 1, 0], [0, end, 0]]))
            self.assertTrue(load_character_model(path).clips)

    def test_joint_motion_combines_skin_and_morph_weights(self):
        # At weight two the morph lowers the tip by .4. Its half-weighted
        # translation lowers it another .5995. Neither alone flips the face.
        path = self.synthetic(1, 0, -.002, vertices=[[0, 0, 0], [1000, 0, 0], [0, 1, 0]],
                              child_weight=.5, morphs=[([[0, 0, 0]]*2 + [[0, -.2, 0]], 0)],
                              animation=(1, 'translation', [[0, 1, 0], [0, -.199, 0]]))
        with self.assertRaises(RigError) as caught:
            load_character_model(path)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_joint_motion_rotation_winding(self):
        # The pivot at y=1 leaves the baked tip at .001 after a half turn.
        path = self.synthetic(1, 0, .002, vertices=[[0, 0, 0], [1000, 0, 0], [0, 1.999, 0]],
                              animation=(1, 'rotation', [[0, 0, 0, 1], [0, 0, 1, 0]]))
        with self.assertRaises(RigError) as caught:
            load_character_model(path)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_two_morphs_refine_winding_with_rounded_bind(self):
        x = [[0, 0, 0], [0, 0, 1], [0, 0, 0]]
        y = [[0, 0, 0], [0, 0, 0], [0, 0, 1]]
        path = self.synthetic(1, 0, child_y=.1, morphs=[(x, 0), (y, 0)])
        self.assertIsNotNone(load_character_model(path).skeleton)
        # Neither target can collapse the face alone.
        lower = [[0, 0, 0]]*2 + [[0, -.3, 0]]
        path = self.synthetic(1, 0, child_y=.1, morphs=[(lower, 0), (lower, 0)])
        with self.assertRaises(RigError) as caught:
            load_character_model(path)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_static_anisotropy_does_not_amplify_rounding(self):
        for motion in (None, (1, 'translation', [[0, .1, 0], [0, .2, 0]]),
                       (1, 'scale', [[100000, 1, 1], [100000, 2, 1]])):
            with self.subTest(motion=motion):
                path = self.synthetic(1, 0, child_y=.1, child_scale=100000, animation=motion)
                self.assertIsNotNone(load_character_model(path).skeleton)

    def test_different_joint_translations_cannot_reverse_thin_triangle(self):
        for height in (.001, 1):
            with self.subTest(height=height):
                # In the second case only the default morph makes the face thin.
                vertices = [[0, 0, 0], [1000, 0, 0], [0, height, 0]]
                morphs = () if height == .001 else [([[0, 0, 0]]*2 + [[0, -.999, 0]], 1)]
                source = self.synthetic(1, 0, -.0005, vertices=vertices, morphs=morphs)
                if not morphs:
                    self.assertIsNotNone(load_character_model(source).skeleton)
                changed = self.synthetic(1, 0, -.002, vertices=vertices, morphs=morphs)
                with self.assertRaises(RigError) as caught:
                    load_character_model(changed)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_animated_zero_default_morph_cannot_reverse_face(self):
        vertices = [[0, 0, 0], [1000, 0, 0], [0, 1, 0]]
        morphs = [([[0, 0, 0]]*2 + [[0, -.999, 0]], 0)]
        source = self.synthetic(1, 0, -.002, vertices=vertices, morphs=morphs,
                                animation=(2, 'weights', [0, 1]))
        with self.assertRaises(RigError) as caught:
            load_character_model(source)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_scale_direction_limits_inverse_translation_error(self):
        # Rounding -10.1 to float32 introduces a Y error of about 3.81e-7.
        for node in (0, 1):
            with self.subTest(node=node):
                safe = self.synthetic(1, 0, child_y=10.1,
                                      animation=(node, 'scale', [[1, 1, 1], [1000, 1, 1]]))
                self.assertTrue(load_character_model(safe).clips)
                unsafe = self.synthetic(1, 0, child_y=-10.1,
                                        animation=(node, 'scale', [[1, 1, 1], [1, 1000, 1]]))
                with self.assertRaises(RigError) as caught:
                    load_character_model(unsafe)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_scale_direction_in_rotated_joint_frame(self):
        # Both world components change, but the error lies on local Y.
        turn = axis_angle([0, 0, 1], np.pi/4).tolist()
        for end in ([1000, 1, 1], [1, 1000, 1]):
            path = self.synthetic(1, 0, child_y=-10.1, root_rotation=turn,
                                  animation=(1, 'scale', [[1, 1, 1], end]))
            if end[0] == 1000:
                self.assertTrue(load_character_model(path).clips)
            else:
                with self.assertRaises(RigError) as caught:
                    load_character_model(path)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_scale_direction_preserves_stationary_edges(self):
        # Even the scalar displacement bound passes (9.54e-5). Winding
        # must account for the fact that the child tip has no local X.
        path = self.synthetic(1, 0, child_y=3.1,
                              animation=(1, 'scale', [[1, 1, 1], [1000, 1, 1]]))
        self.assertTrue(load_character_model(path).clips)

    def test_scale_direction_limits_morph_only_error(self):
        # The base is in XZ. Only the morph exposes the Y column mismatch.
        vertices = [[0, 0, 0], [1, 0, 0], [0, 0, 1]]
        morphs = [([[0, 0, 0]]*2 + [[0, .1, 0]], 0)]
        for node in (0, 1):
            with self.subTest(node=node):
                safe = self.synthetic(1, 0, vertices=vertices, y_delta=1e-6, morphs=morphs,
                                      animation=(node, 'scale', [[1, 1, 1], [1000, 1, 1]]))
                self.assertTrue(load_character_model(safe).clips)
                unsafe = self.synthetic(1, 0, vertices=vertices, y_delta=1e-6, morphs=morphs,
                                        animation=(node, 'scale', [[1, 1, 1], [1, 1000, 1]]))
                with self.assertRaises(RigError) as caught:
                    load_character_model(unsafe)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_animated_joint_or_ancestor_scale_cannot_amplify_bind_error(self):
        # At the final key, the source and baked vertices differ by two units.
        source_y = 1 + 1000 * (1 - 1 - .002)
        baked_y = 1 + 1000 * (1 - 1)
        self.assertAlmostEqual(abs(source_y - baked_y), 2)
        for node in (0, 1):
            with self.subTest(scale_node=node):
                source = self.synthetic(1, 0, -.002,
                                        vertices=[[0, 0, 0], [1000, 0, 0], [0, 1, 0]],
                                        animation=(node, 'scale', [[1, 1, 1], [1000, 1000, 1000]]))
                with self.assertRaises(RigError) as caught:
                    load_character_model(source)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_morphs_expose_bind_error_on_unused_base_axis(self):
        vertices = [[0, 0, 0], [0, 1, 0], [0, 0, 1]]
        # X is unused at rest. Two idle targets can add at opposite weight limits.
        for shear, defaults in ((.05, [1]), (.00003, [0, 0]), (.00002, [0, 0])):
            with self.subTest(shear=shear):
                morphs = [([[(-1)**i, 0, 0]]*3, weight) for i, weight in enumerate(defaults)]
                source = self.synthetic(1, 0, vertices=vertices, x_scale=10000, x_shear=shear, morphs=morphs)
                if shear == .00002:
                    mesh = load_character_model(source).geometry.meshes[0]
                    np.testing.assert_array_equal(mesh.morphs['morph-0']['POSITION'], [[10000, 0, 0]]*3)
                else:
                    with self.assertRaises(RigError) as caught:
                        load_character_model(source)
                    self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_large_x_scale_cannot_hide_weighted_y_mismatch(self):
        valid = self.synthetic(1, 0, x_scale=10000)
        self.assertIsNotNone(load_character_model(valid).skeleton)
        changed = self.synthetic(1, 0, x_scale=10000, y_delta=.05)
        with self.assertRaises(RigError) as caught:
            load_character_model(changed)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_rounded_inverse_translations_after_world_offset(self):
        for offset in (0, 1024, -1024, 1024.00005):
            with self.subTest(offset=offset):
                source = self.synthetic(1, offset, child_x=.1)
                mesh = load_character_model(source).geometry.meshes[0]
                root_x = offset - float(np.float32(offset))
                child_x = offset + .1 - float(np.float32(offset + .1))
                expected = [[root_x, 0, 0], [1 + root_x, 0, 0], [child_x, 1, 0]]
                np.testing.assert_allclose(mesh.positions, expected, rtol=0, atol=1e-4)
                with self.assertRaises(RigError) as caught:
                    load_character_model(self.perturb(source, .00025))
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_overlapping_rounding_boxes_cannot_move_weighted_vertices(self):
        for weight in (1, .5):
            # Keep scaled joint coordinates within the schema limit. Powers
            # of two preserve the one-step change and the -.75 relative shift.
            for scale, size in ((.01, 1), (1, 1), (100, 1/128), (1000, 1/1024)):
                source = self.synthetic(size, 10000000*size, child_x=.25*size, child_weight=weight)
                changed = self.perturb(source, -size)
                with self.subTest(weight=weight, scale=scale):
                    with self.assertRaises(RigError) as caught:
                        load_character_model(changed, scale=scale)
                    self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_opposing_bind_errors_cannot_cancel_when_one_joint_rotates(self):
        # Both children sit halfway between float32 translations. Their
        # opposite half-unit errors cancel at rest but add after a half turn.
        offset = 10000000
        for weight in (.00008, .00015, .5):
            with self.subTest(weight=weight):
                builder = GltfBuilder()
                attrs = dict(POSITION=builder.accessor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], 'VEC3', bounds=True),
                             JOINTS_0=builder.accessor([[0, 1, 2, 0]]*3, 'VEC4', 5123),
                             WEIGHTS_0=builder.accessor([[1-2*weight, weight, weight, 0]]*3, 'VEC4'))
                inverse = np.stack([np.eye(4)]*3)
                inverse[:, 0, 3] = [-offset, -offset, -offset-1]
                sampler = dict(input=builder.accessor([0, 1], 'SCALAR', bounds=True),
                               output=builder.accessor([[0, 0, 0, 1], [0, 0, 1, 0]], 'VEC4'))
                channel = dict(sampler=0, target=dict(node=1, path='rotation'))
                builder.json.update(
                    meshes=[dict(primitives=[dict(attributes=attrs)])],
                    nodes=[dict(translation=[offset, 0, 0], children=[1, 2]),
                           dict(translation=[.5, 0, 0]), dict(translation=[.5, 0, 0]), dict(mesh=0, skin=0)],
                    skins=[dict(joints=[0, 1, 2], inverseBindMatrices=builder.accessor(inverse, 'MAT4'))],
                    animations=[dict(samplers=[sampler], channels=[channel])],
                    scenes=[dict(nodes=[0, 3])])
                path = self.root/'opposing.glb'
                builder.write(path)
                # The combined displacement at the last key equals weight.
                if weight <= 1e-4:
                    self.assertTrue(load_character_model(path).clips)
                else:
                    with self.assertRaises(RigError) as caught:
                        load_character_model(path)
                    self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_nearly_parallel_columns_cannot_reverse_weighted_triangle(self):
        # The child controls the Y vertex. Baking the root would change
        # the signed double area from -100 to +100.
        positive = [10000, .01, 0]
        negative = [10000, -.01, 0]
        for columns in ((positive, negative), (negative, positive)):
            with self.subTest(columns=columns):
                source = self.synthetic(1, 0, x_scale=10000, y_columns=columns)
                with self.assertRaises(RigError) as caught:
                    load_character_model(source)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_rotated_inverse_rounding_is_confined_to_its_axis(self):
        worlds = np.array([np.eye(4), np.eye(4)])
        worlds[:, :2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        worlds[:, :3, 3] = np.array([[1024], [1024.1]]) * worlds[:, :3, 0]
        inverse = np.linalg.inv(worlds).astype(np.float32)
        positions = np.eye(3)
        self.assertTrue(_consistent_bind_shapes(worlds @ inverse, worlds, positions, inverse))
        inverse[1, 1, 3] += .00003
        self.assertFalse(_consistent_bind_shapes(worlds @ inverse, worlds, positions, inverse))

    def test_differently_rotated_rounding_boxes_share_nonzero_bind(self):
        worlds = np.array([np.eye(4), np.eye(4)])
        worlds[0, :3, 3] = [1024.00005, 0, 1]
        worlds[1, :2, :2] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        worlds[1, :3, 3] = [724*np.sqrt(2), .00004, 1]
        bind = np.eye(4)
        bind[2, 3] = 1
        inverse = (np.linalg.inv(worlds) @ bind).astype(np.float32)
        positions = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        self.assertTrue(_consistent_bind_shapes(worlds @ inverse, worlds, positions, inverse))
        inverse[1, 0, 3] += .00025
        self.assertFalse(_consistent_bind_shapes(worlds @ inverse, worlds, positions, inverse))

    def test_tiny_and_offset_rigs_reject_translation_and_linear_changes(self):
        for size, offset in ((1e-3, 0), (1, 1e6)):
            for delta, linear in ((size*.01, 0), (0, .01)):
                path = self.synthetic(size, offset, delta, linear)
                for scale in (.01, 1, 100, 1000):
                    with self.subTest(size=size, offset=offset, delta=delta, linear=linear, scale=scale):
                        with self.assertRaises(RigError) as caught:
                            load_character_model(path, scale=scale)
                        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

    def test_large_morph_normals_do_not_bypass_winding_check(self):
        def large_gltf(shear, morphs):
            builder = GltfBuilder()
            positions = builder.accessor([[0, 0, 0], [1e35, 0, 0], [1e35, 1e35, 0]], 'VEC3', bounds=True)
            joints = builder.accessor([[0, 0, 0, 0]]*2 + [[0, 1, 0, 0]], 'VEC4', 5123)
            weights = builder.accessor([[1, 0, 0, 0]]*2 + [[0, 1, 0, 0]], 'VEC4')
            inverse = [np.diag([1e34, 1e34, 1e34, 1.]), np.diag([1e34, 1e34, 1e34, 1.])]
            row, col, amount = shear
            inverse[1][row, col] = amount
            inverse[1][1, 3] = -2**-20
            targets = [dict(POSITION=builder.accessor(values, 'VEC3', bounds=True)) for values in morphs]
            builder.json.update(
                meshes=[dict(primitives=[dict(attributes=dict(POSITION=positions, JOINTS_0=joints, WEIGHTS_0=weights),
                                              targets=targets)],
                             weights=[0.]*len(morphs))],
                nodes=[dict(scale=[1e9, 1e9, 1e9], children=[1]),
                       dict(translation=[0, 2**-20, 0]), dict(mesh=0, skin=0)],
                skins=[dict(joints=[0, 1], inverseBindMatrices=builder.accessor(inverse, 'MAT4'))],
                scenes=[dict(nodes=[0, 2])])
            path = self.root/'large-morph.glb'
            builder.write(path)
            return path

        lower = [[0, 0, 0]]*2 + [[0, -1e35, 0]]
        parallel = [[0, 0, 0]]*2 + [[1e35, 0, 0]]
        # At weight 0.9999975, source and baked normals have opposite Z signs.
        for morphs in ([lower], [lower, parallel]):
            with self.subTest(morph_count=len(morphs), reversing=True):
                with self.assertRaises(RigError) as caught:
                    load_character_model(large_gltf((1, 0, -5e28), morphs), scale=.01)
                self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')
        # A shear that keeps positive height preserves winding even when two
        # morphs require box subdivision at 1e78 scale (1e156 cross products).
        lift = [[0, 0, 0]]*2 + [[0, .4e35, 0]]
        tilt = [[0, 0, 0]]*2 + [[0, 0, 1e35]]
        self.assertIsNotNone(load_character_model(large_gltf((1, 0, 5e28), [lift, tilt]), scale=.01).skeleton)

        # Direct check when cross products themselves overflow float64 to inf/NaN.
        triangles = np.array([[0, 1, 2]])
        baked = np.array([[0., 0, 0], [1e160, 0, 0], [1e160, 1e160, 0]])
        delta = np.array([[0., 0, 0], [0, 0, 0], [0, -1e160, 0]])
        zero = np.zeros_like(baked)
        reversing = np.array([[0., 0, 0], [0, 0, 0], [0, -5e154, 0]])
        preserving = np.array([[0., 0, 0], [0, 0, 0], [5e154, 0, 0]])
        self.assertFalse(_preserves_morph_winding(triangles, baked, reversing, [(delta, zero)], 2**20))
        self.assertTrue(_preserves_morph_winding(triangles, baked, preserving, [(delta, zero)], 2**20))
        # Two morphs whose individual cross terms stay finite while |ab x ac| overflows to +inf.
        half = np.array([[0., 0, 0], [0, 0, 0], [0, -0.6e148, 0]])
        baked_inf = np.array([[0., 0, 0], [1e160, 0, 0], [1e160, 2e148, 0]])
        shift_inf = np.array([[0., 0, 0], [0, 0, 0], [0, -1e140, 0]])
        self.assertFalse(_preserves_morph_winding(triangles, baked_inf, shift_inf, [(half, zero), (half, zero)], 2**20))

    def test_small_scale_rotated_joints_keep_zonotope_face_normals(self):
        rotation = axis_angle([1, 1, 1], 1.)
        matrix = 1e-9 * qmatrix(rotation)
        bind = np.eye(4)
        bind[:3, 3] = matrix @ [1e4, 1e4, 0]
        world0 = np.eye(4)
        world0[:3, :3] = matrix
        world0[:3, 3] = matrix @ [1e12, 1e12, 0]
        world1 = np.eye(4)
        world1[:3, :3] = matrix
        world1[:3, 3] = matrix @ [1e12, 1e12, 0]
        worlds = np.stack((world0, world1))
        inverses = (np.linalg.inv(worlds) @ bind).astype(np.float32)

        def tiny_gltf(perturb_z):
            builder = GltfBuilder()
            positions = builder.accessor([[0, 0, 0], [1e-6, 0, 0], [0, 1e-6, 0]], 'VEC3', bounds=True)
            joints = builder.accessor([[0, 0, 0, 0]]*2 + [[0, 1, 0, 0]], 'VEC4', 5123)
            weights = builder.accessor([[1, 0, 0, 0]]*2 + [[0, 1, 0, 0]], 'VEC4')
            inv = inverses.copy()
            inv[0, 2, 3] = perturb_z
            builder.json.update(
                meshes=[dict(primitives=[dict(attributes=dict(POSITION=positions, JOINTS_0=joints, WEIGHTS_0=weights))])],
                nodes=[dict(translation=world0[:3, 3].tolist(), rotation=rotation.tolist(), scale=[1e-9, 1e-9, 1e-9]),
                       dict(translation=world1[:3, 3].tolist(), rotation=rotation.tolist(), scale=[1e-9, 1e-9, 1e-9]),
                       dict(mesh=0, skin=0)],
                skins=[dict(joints=[0, 1], inverseBindMatrices=builder.accessor(inv, 'MAT4'))],
                scenes=[dict(nodes=[0, 1, 2])])
            path = self.root/'tiny-rotated.glb'
            builder.write(path)
            return path

        self.assertIsNotNone(load_character_model(tiny_gltf(0.), scale=1000).skeleton)
        with self.assertRaises(RigError) as caught:
            load_character_model(tiny_gltf(.05), scale=1000)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_SHAPE')

        # Direct check across extreme bone scales (underflow and overflow of unnormalized cross products).
        for bone_scale in (1e-9, 1e-200, 1e80):
            with self.subTest(bone_scale=bone_scale):
                scaled = bone_scale * qmatrix(rotation)
                w = np.array([np.eye(4), np.eye(4)])
                w[:, :3, :3] = scaled
                w[0, :3, 3] = scaled @ [1e12, 1e12, 0]
                w[1, :3, 3] = scaled @ [1e12, 1e12, 0]
                b = np.eye(4)
                b[:3, :3] = scaled
                b[:3, 3] = scaled @ [1e4, 1e4, 0]
                inv = (np.linalg.inv(w) @ b).astype(np.float32).astype(float)
                pos = np.array([[0., 0, 0], [1e3, 0, 0], [0, 1e3, 0]])
                self.assertTrue(_consistent_bind_shapes(w @ inv, w, pos, inv))
                inv[0, 2, 3] = .05
                self.assertFalse(_consistent_bind_shapes(w @ inv, w, pos, inv))


class RigImportScaleNoiseTests(unittest.TestCase):
    """Float32 bone-scale noise is removed; shear above it is still refused."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.positions = np.array([[0, 0, 0], [1, 1, 0], [0, 0, 1.]])

    def chain(self, scales, *, matrix=False, clip=None, turns=None, skew=False, all_scales=False,
              scale_clips=(), translation_clip=None, child_translation=None, offset=(0., .25, .1),
              extra_nodes=()):
        """Skin one triangle to a bone chain; by default every child bends away from its parent."""
        turns = [0.]+[.8]*(len(scales)-1) if turns is None else turns
        builder = GltfBuilder();nodes = [];world = np.eye(4);inverse = []
        for i, (scale, turn) in enumerate(zip(scales, turns)):
            node = dict(translation=list(offset), scale=list(map(float, scale)),
                        rotation=axis_angle([1, .3, .2], turn).tolist())
            if i == 1 and child_translation is not None:node['translation'] = child_translation
            local = node_matrix(node);world = world @ local
            if skew and i < 2:
                local[0, 1] += 8e-7
                world = (np.linalg.inv(inverse[-1]) if inverse else np.eye(4)) @ local
            if matrix:node = dict(matrix=local.T.ravel().tolist())
            if i+1 < len(scales):node['children'] = [i+1]
            nodes.append(node);inverse.append(np.linalg.inv(world))
        attributes = dict(POSITION=builder.accessor(self.positions, 'VEC3', bounds=True),
                          JOINTS_0=builder.accessor([[0, 0, 0, 0]]*3, 'VEC4', 5123),
                          WEIGHTS_0=builder.accessor([[1, 0, 0, 0]]*3, 'VEC4'))
        builder.json['meshes'] = [dict(primitives=[dict(attributes=attributes, indices=builder.accessor([0, 1, 2], 'SCALAR', 5123))])]
        builder.json['skins'] = [dict(joints=list(range(len(scales))), inverseBindMatrices=builder.accessor(inverse, 'MAT4'))]
        mesh_node = len(nodes)
        builder.json['nodes'] = nodes+[dict(mesh=0, skin=0)]+list(extra_nodes)
        extra_start = mesh_node+1
        extra_children = {child for node in extra_nodes for child in node.get('children', [])}
        extra_roots = [node_id for node_id in range(extra_start, len(builder.json['nodes']))
                       if node_id not in extra_children]
        builder.json['scenes'] = [dict(nodes=[0, mesh_node]+extra_roots)]
        if clip:
            interpolation, times, keys = clip
            sampler = dict(input=builder.accessor(times, 'SCALAR', bounds=True), output=builder.accessor(keys, 'VEC3'), interpolation=interpolation)
            targets = range(len(scales)-1) if all_scales else [0]
            builder.json['animations'] = [dict(name='move', samplers=[sampler], channels=[dict(sampler=0, target=dict(node=i, path='scale')) for i in targets])]
        for node, (interpolation, times, keys) in scale_clips:
            animation = builder.json.setdefault('animations', [dict(name='move', samplers=[], channels=[])])[0]
            sampler = len(animation['samplers'])
            animation['samplers'].append(dict(input=builder.accessor(times, 'SCALAR', bounds=True),
                                               output=builder.accessor(keys, 'VEC3'), interpolation=interpolation))
            animation['channels'].append(dict(sampler=sampler, target=dict(node=node, path='scale')))
        if translation_clip:
            interpolation, times, keys = translation_clip
            animation = builder.json.setdefault('animations', [dict(name='move', samplers=[], channels=[])])[0]
            sampler = len(animation['samplers'])
            animation['samplers'].append(dict(input=builder.accessor(times, 'SCALAR', bounds=True),
                                               output=builder.accessor(keys, 'VEC3'), interpolation=interpolation))
            animation['channels'].append(dict(sampler=sampler, target=dict(node=1, path='translation')))
        path = self.root/'chain.glb'
        builder.write(path)
        return path

    def assert_shear(self, path):
        with self.assertRaises(RigError) as caught:load_character_model(path)
        self.assertEqual(caught.exception.report['code'], 'RIG_SHEAR')

    def bones(self, model):
        return [next(b for b in model.skeleton['bones'] if b['evidence']['reference'] == f'glTF node {i}')
                for i in range(len(model.skeleton['bones'])-('import-root' == model.skeleton['root']))]

    def scales(self, model):
        return np.array([b['rest']['scale'] for b in self.bones(model)])

    def test_committed_blender_exports_import_with_their_joints_and_clips(self):
        for name in ('humanoid', 'quadruped', 'robotic', 'winged-creature'):
            with self.subTest(name=name):
                folder = ROOT/'examples/rig-3d'/name/'exports'
                model, native = (load_character_model(folder/f) for f in ('character.roundtrip.glb', 'character.glb'))
                actual, expected = ({b['id']: np.array(b['head']) for b in m.skeleton['bones']} for m in (model, native))
                self.assertEqual(set(actual), set(expected))
                # Blender saved the winged creature in a clip pose that lowers its root by 45 mm.
                root = native.skeleton['root']
                for bone in expected:
                    np.testing.assert_allclose(actual[bone]-actual[root], expected[bone]-expected[root], atol=1e-5)
                self.assertEqual(set(model.clips), set(native.clips))
                poses = [None]
                for clip in model.clips.values():
                    pose = dict(bones={}, morphs={});poses.append(pose)
                    for track in clip['tracks']:
                        if track['path'] != 'weights':
                            pose['bones'].setdefault(track['target'], {})[track['path']] = track['values'][len(track['values'])//2]
                for pose in poses:
                    for world in evaluate_fk(model.skeleton, pose).values():decompose(world)

    def test_scale_noise_becomes_uniform_without_moving_joints_or_vertices(self):
        for matrix in (False, True):
            for unit in (.01, 1., 100.):
                with self.subTest(matrix=matrix, unit=unit):
                    path = self.chain([BLENDER_SCALE, [1, 1, 1], BLENDER_SCALE[::-1], [1, 1, 1]], matrix=matrix)
                    before = path.read_bytes()
                    model = load_character_model(path, scale=unit)
                    self.assertEqual(path.read_bytes(), before)
                    scales = self.scales(model)
                    np.testing.assert_allclose(scales, scales[:, :1]*[1, 1, 1], rtol=1e-12)
                    np.testing.assert_allclose(scales[:, 0], [unit, 1, 1, 1], rtol=1e-5)
                    world = np.eye(4)
                    for node, bone in zip(read_document(path)['nodes'], self.bones(model)):
                        world = world @ node_matrix(node)
                        np.testing.assert_allclose(bone['head'], world[:3, 3]*unit, rtol=1e-12, atol=1e-14)
                    np.testing.assert_allclose(model.geometry.meshes[0].positions, self.positions*unit, atol=1e-6*unit)

    def test_two_joint_scale_noise_survives_animated_child_bends(self):
        """Near-uniform ancestor noise is repaired before animated FK can shear."""
        builder = GltfBuilder()
        positions = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
        pos = builder.accessor(positions, 'VEC3', bounds=True)
        joints = builder.accessor([[0, 1, 0, 0]]*3, 'VEC4', 5123)
        weights = builder.accessor([[.5, .5, 0, 0]]*3, 'VEC4')
        root = dict(scale=BLENDER_SCALE, children=[1])
        child = dict(translation=[0, 1, 0])
        isolated = dict(scale=[1., 1., 1.])
        root_world = node_matrix(root)
        child_world = root_world @ node_matrix(child)
        inverse = builder.accessor([np.linalg.inv(root_world), np.linalg.inv(child_world), np.eye(4)], 'MAT4')
        builder.json.update(
            meshes=[dict(primitives=[dict(attributes=dict(POSITION=pos, JOINTS_0=joints, WEIGHTS_0=weights))])],
            nodes=[root, child, isolated, dict(mesh=0, skin=0)],
            skins=[dict(joints=[0, 1, 2], inverseBindMatrices=inverse)],
            scenes=[dict(nodes=[0, 2, 3])])
        times = builder.accessor([0., 1.], 'SCALAR', bounds=True)
        scale_values = builder.accessor([BLENDER_SCALE, [1.000003, 1., 1.000024]], 'VEC3')
        angles = [0., .35, .8]
        rotation_values = builder.accessor([axis_angle([0, 0, 1], a) for a in angles], 'VEC4')
        builder.json['animations'] = [dict(
            name='bend', samplers=[dict(input=times, output=scale_values),
                                   dict(input=builder.accessor([0., .5, 1.], 'SCALAR', bounds=True), output=rotation_values),
                                   dict(input=times, output=builder.accessor([[1.00001, 1., 1.00002],
                                                                            [1.00002, 1., 1.00001]], 'VEC3'))],
            channels=[dict(sampler=0, target=dict(node=0, path='scale')),
                      dict(sampler=1, target=dict(node=1, path='rotation')),
                      dict(sampler=2, target=dict(node=2, path='scale'))])]
        path = self.root/'two-joint-bend.glb'
        builder.write(path)

        model = load_character_model(path)
        bones = self.bones(model)
        self.assertEqual(len(bones), 3)
        np.testing.assert_allclose([bone['head'] for bone in bones], [[0, 0, 0], [0, 1, 0], [0, 0, 0]], atol=1e-12)
        np.testing.assert_allclose(model.geometry.meshes[0].positions, positions, atol=1e-12)
        rest_worlds = evaluate_fk(model.skeleton)
        source_inverses = [np.linalg.inv(root_world), np.linalg.inv(child_world), np.eye(4)]
        source_skin = np.zeros((len(positions), 3))
        for vertex_index, vertex in enumerate(positions):
            point = np.append(vertex, 1.)
            for joint_index, bone in enumerate(bones):
                weight = .5 if joint_index < 2 else 0.
                source_skin[vertex_index] += weight * (rest_worlds[bone['id']] @ source_inverses[joint_index] @ point)[:3]
        np.testing.assert_allclose(source_skin, positions, atol=3e-5)
        scales = self.scales(model)
        np.testing.assert_allclose(scales[0], [np.mean(BLENDER_SCALE)]*3, rtol=1e-12)
        self.assertTrue(any('evened out' in warning for warning in model.report['warnings']))
        clip = model.clips['bend']
        rotation = next(track for track in clip['tracks'] if track['path'] == 'rotation')
        scale = next(track for track in clip['tracks'] if track['path'] == 'scale')
        isolated_id = next(bone['id'] for bone in bones if bone['evidence']['reference'] == 'glTF node 2')
        isolated_scale = next(track for track in clip['tracks'] if track['target'] == isolated_id and track['path'] == 'scale')
        expected_isolated_scales = np.array([[1.00001, 1., 1.00002],
                                             [1.00002, 1., 1.00001]], dtype=np.float32).astype(float)
        np.testing.assert_array_equal(isolated_scale['values'], expected_isolated_scales)
        for time in np.linspace(0, 1, 17):
            pose = {'bones': {rotation['target']: {'rotation': evaluate_track(rotation, time).tolist()},
                              scale['target']: {'scale': evaluate_track(scale, time).tolist()}}}
            for world in evaluate_fk(model.skeleton, pose).values():
                decompose(world)

    def test_repaired_branch_preserves_unrelated_zero_scale_keys(self):
        for shared_parent in (False, True):
            for angle in (0., .8):
                with self.subTest(shared_parent=shared_parent, angle=angle):
                    builder = GltfBuilder()
                    nodes = [dict(children=[1, 3]), dict(scale=BLENDER_SCALE, children=[2]),
                             dict(translation=[0, 1, 0]), dict(children=[4]),
                             dict(translation=[0, 1, 0]), dict(mesh=0, skin=0)]
                    if not shared_parent:
                        nodes[0]['children'] = [1]
                    positions = builder.accessor(self.positions, 'VEC3', bounds=True)
                    joints = builder.accessor([[0, 0, 0, 0]]*3, 'VEC4', 5123)
                    weights = builder.accessor([[1, 0, 0, 0]]*3, 'VEC4')
                    worlds = [np.eye(4), node_matrix(nodes[1]),
                              node_matrix(nodes[1]) @ node_matrix(nodes[2]),
                              np.eye(4), node_matrix(nodes[4])]
                    builder.json.update(
                        nodes=nodes, scenes=[dict(nodes=[0, 5] + ([] if shared_parent else [3]))],
                        meshes=[dict(primitives=[dict(attributes=dict(POSITION=positions, JOINTS_0=joints, WEIGHTS_0=weights))])],
                        skins=[dict(joints=list(range(5)), inverseBindMatrices=builder.accessor([np.linalg.inv(w) for w in worlds], 'MAT4'))])
                    times = builder.accessor([0., 1.], 'SCALAR', bounds=True)
                    values = [[1., 1., 1.], [0., 1., 1.]]
                    builder.json['animations'] = [dict(name='move', samplers=[
                        dict(input=times, output=builder.accessor([axis_angle([0, 0, 1], a) for a in (0., angle)], 'VEC4')),
                        dict(input=times, output=builder.accessor(values, 'VEC3'))],
                        channels=[dict(sampler=0, target=dict(node=2, path='rotation')),
                                  dict(sampler=1, target=dict(node=3, path='scale'))])]
                    path = self.root/'unrelated-zero.glb'
                    builder.write(path)
                    model = load_character_model(path)
                    self.assertTrue(any('evened out' in w for w in model.report['warnings']))
                    track = next(t for t in model.clips['move']['tracks'] if t['path'] == 'scale')
                    np.testing.assert_array_equal(track['values'], values)

    def test_unrelated_scene_scale_noise_does_not_repair_clean_skeleton_animation(self):
        path = self.chain(
            [[1, 1, 1], [1, 1, 1]], turns=[0., 0.],
            extra_nodes=[dict(scale=BLENDER_SCALE, children=[4]),
                         dict(rotation=axis_angle([0, 0, 1], .8).tolist())],
            scale_clips=[(0, ('LINEAR', [0., 1.], [[1., 1., 1.], [0., 1., 1.]]))])
        document = read_gltf(path)
        parents, _, order = scene_graph(document)
        self.assertIn(3, _scale_noise_ancestors(document.json['nodes'], parents, order))

        model = load_character_model(path)
        self.assertFalse(any('evened out' in warning for warning in model.report['warnings']))
        track = next(track for track in model.clips['move']['tracks'] if track['path'] == 'scale')
        np.testing.assert_array_equal(track['values'], [[1., 1., 1.], [0., 1., 1.]])

    def test_rest_shear_fallback_repairs_unselected_animated_scale_ancestors(self):
        noisy = [1.0000143, 1., 1.0000235]
        for child_has_scale_track in (False, True):
            with self.subTest(child_has_scale_track=child_has_scale_track):
                clips = [(1, ('LINEAR', [0., 1.], [noisy, noisy]))]
                if child_has_scale_track:
                    clips.append((2, ('LINEAR', [0., 1.], [noisy, noisy])))
                path = self.chain([BLENDER_SCALE, [1, 1, 1], [1, 1, 1]],
                                  turns=[0., 0., .8], scale_clips=clips)

                model = load_character_model(path)
                bones = self.bones(model)
                tracks = {track['target']: track for track in model.clips['move']['tracks']
                          if track['path'] == 'scale'}
                ancestor = next(b for b in bones if b['evidence']['reference'] == 'glTF node 1')
                even = np.asarray(noisy, dtype=np.float32).astype(float).mean()
                np.testing.assert_allclose(tracks[ancestor['id']]['values'],
                                           np.full((2, 3), even), rtol=1e-12)
                for time in np.linspace(0., 1., 9):
                    pose = {'bones': {bone: {'scale': evaluate_track(track, time).tolist()}
                                      for bone, track in tracks.items()}}
                    for world in evaluate_fk(model.skeleton, pose).values():
                        decompose(world)

    def test_shear_above_the_noise_is_still_refused(self):
        for spread in (1.1e-4, 1e-3, .01, .5):
            for other in ([1, 1, 1], BLENDER_SCALE):
                for matrix in (False, True):
                    with self.subTest(spread=spread, other=other, matrix=matrix):
                        self.assert_shear(self.chain([[1, 1+spread, 1], other, other], matrix=matrix))

    def test_reflections_are_still_refused(self):
        for reflected in ([-1, 1, 1], [-1, -1, -1], [-1.00002, 1, 1]):
            with self.subTest(reflected=reflected):
                self.assert_shear(self.chain([BLENDER_SCALE, reflected, [1, 1, 1]]))

    def test_small_scales_cannot_add_up_to_real_shear(self):
        # Every bone is inside the noise limit, but together they stretch one axis by 0.2%.
        scales = [[1, 1, 1.00009]]*24+[[1, 1, 1]]
        load_character_model(self.chain(scales, turns=[0.]*25))
        self.assert_shear(self.chain(scales, turns=[0.]*24+[.8]))

    def test_accepted_skeletons_keep_their_exact_scales(self):
        # Uneven scales that no rotated child turns into shear were always accepted.
        for scales in ([BLENDER_SCALE], [[1, 1, 1], BLENDER_SCALE], [[1, 1, 1], [1, 2, 1]]):
            with self.subTest(scales=scales):
                np.testing.assert_allclose(self.scales(load_character_model(self.chain(scales))), scales, rtol=0, atol=1e-14)

    def test_real_scales_survive_beside_noise(self):
        model = load_character_model(self.chain([BLENDER_SCALE, [2, 2, 2], [1, 1.5, .5]]))
        np.testing.assert_allclose(self.scales(model)[1:], [[2, 2, 2], [1, 1.5, .5]], rtol=1e-12)

    def test_fallback_repairs_near_uniform_scale_keys_beside_real_motion(self):
        tangent, stretch = [.1, .2, .3], [1, 1.5, 1]
        for interpolation in ('LINEAR', 'STEP', 'CUBICSPLINE'):
            with self.subTest(interpolation=interpolation):
                cubic = interpolation == 'CUBICSPLINE'
                keys = [tangent, BLENDER_SCALE, tangent, tangent, stretch, tangent] if cubic else [BLENDER_SCALE, stretch]
                # Real scale animation on a non-leaf is safe when its child is aligned.
                path = self.chain([BLENDER_SCALE, [1, 1, 1], [1, 1, 1]], turns=[0, .8, 0],
                                  scale_clips=[(1, (interpolation, [0, 1], keys))])
                model = load_character_model(path)
                track = model.clips['move']['tracks'][0]
                source_noise = np.asarray(BLENDER_SCALE, dtype=np.float32).astype(float)
                np.testing.assert_allclose(track['values'][0], np.full(3, source_noise.mean()), rtol=1e-12)
                np.testing.assert_allclose(track['values'][1], stretch, rtol=1e-12)
                if cubic:np.testing.assert_allclose(track['in_tangents'], [tangent]*2, rtol=1e-6)
                pose = {'bones': {track['target']: {'scale': evaluate_track(track, .5).tolist()}}}
                for world in evaluate_fk(model.skeleton, pose).values():decompose(world)

    def test_matrix_skew_accepted_by_existing_validation_is_unchanged(self):
        model = load_character_model(self.chain([[1, 1, 1], [1, 1, 1], [1, 1, 1.00005]],
                                                matrix=True, skew=True, turns=[0, 0, 0]))
        np.testing.assert_allclose(self.scales(model)[2], [1, 1, 1.00005], atol=1e-12)
        self.assertFalse(any('evened out' in w for w in model.report['warnings']))

    def test_repair_warning_only_when_needed(self):
        for scales, expected in (([BLENDER_SCALE, [1, 1, 1]], True),
                                 ([[1, 1, 1], [1, 1, 1]], False),
                                 ([[1, 1, 1], [1, 2, 1]], False)):
            path = self.chain(scales)
            model = load_character_model(path)
            self.assertEqual(any('evened out' in w for w in model.report['warnings']), expected)
            if expected:
                run = create_run(path, self.root/'run', identifier='noise-fixture', fixture=True)
                report = json.loads((run.root/'validation/import.json').read_text())
                self.assertTrue(any('evened out' in w for w in report['warnings']))

    def test_cubic_control_noise_does_not_restore_shear(self):
        tangent = [1, 1, 1.00002]
        keys = [tangent, BLENDER_SCALE, tangent, tangent, BLENDER_SCALE, tangent]
        model = load_character_model(self.chain([BLENDER_SCALE, [1, 1, 1]],
                                                clip=('CUBICSPLINE', [0, 2], keys)))
        track = model.clips['move']['tracks'][0]
        for time in np.linspace(0, 2, 21):
            pose = {'bones': {track['target']: {'scale': evaluate_track(track, time).tolist()}}}
            for world in evaluate_fk(model.skeleton, pose).values():decompose(world)

    def test_cubic_scale_curve_can_be_rounding_noise_beyond_its_control_hull(self):
        # Controls differ by 1.2e-4. The two tangents cancel enough that the
        # largest difference on the curve is only about 3.46e-5.
        for dt in (.25, 1., 2.):
            with self.subTest(segment_seconds=dt):
                tangent = [0, 0, .00036/dt]
                keys = [[0, 0, 0], [1, 1, 1], tangent, tangent, [1, 1, 1], [0, 0, 0]]
                path = self.chain([BLENDER_SCALE, [1, 1, 1]], clip=('CUBICSPLINE', [1, 1+dt], keys))
                model = load_character_model(path, scale=dt)
                track = model.clips['move']['tracks'][0]
                for u in np.linspace(0, 1, 21):
                    value = evaluate_track(track, 1+u*dt)
                    np.testing.assert_allclose(value/dt, 1+u*(u-1)*(2*u-1)*.00012, atol=1e-11, rtol=0)
                    pose = {'bones': {track['target']: {'scale': value.tolist()}}}
                    for world in evaluate_fk(model.skeleton, pose).values():decompose(world)

    def test_repair_refuses_cubic_shear_between_uniform_keys(self):
        tangent = [0, 0, .00144]
        keys = [[0, 0, 0], [1, 1, 1], tangent, tangent, [1, 1, 1], [0, 0, 0]]
        path = self.chain([BLENDER_SCALE, [1, 1, 1]], clip=('CUBICSPLINE', [0, 1], keys))
        with self.assertRaises(RigError) as caught:
            load_character_model(path)
        self.assertEqual(caught.exception.report['code'], 'RIG_SHEAR')
        self.assertIn('animation may contain shear', str(caught.exception))

    def test_repair_cannot_break_compensating_ancestor_scales(self):
        noisy = [1, 1, 1.00009]
        unit = [1, 1, 1]
        tracks = [noisy, [1, 1, 2], [1, 1, 1/(2*noisy[2])]]
        turns = [0, 0, 0, .8]
        for interpolation in ('STEP', 'LINEAR', 'CUBICSPLINE'):
            with self.subTest(interpolation=interpolation):
                scale_clips = []
                for node, key in enumerate(tracks):
                    keys = [[0, 0, 0], key, [0, 0, 0]]*2 if interpolation == 'CUBICSPLINE' else [key]*2
                    scale_clips.append((node, (interpolation, [0, 1], keys)))
                path = self.chain([noisy, unit, unit, unit], turns=turns, scale_clips=scale_clips)
                # Compare the source axes with the independently averaged root.
                scales = np.asarray(tracks, dtype=np.float32).astype(float)
                turn = node_matrix(read_document(path)['nodes'][3])
                decompose(np.diag([*scales.prod(axis=0), 1]) @ turn)
                scales[0] = scales[0].mean()
                with self.assertRaises(RigError) as uncompensated:
                    decompose(np.diag([*scales.prod(axis=0), 1]) @ turn)
                self.assertEqual(uncompensated.exception.report['code'], 'RIG_SHEAR')
                with self.assertRaises(RigError) as caught:
                    load_character_model(path)
                self.assertEqual(caught.exception.report['code'], 'RIG_SHEAR')
                self.assertIn('animation may contain shear', str(caught.exception))

    def test_accumulated_animated_scale_repair_is_refused(self):
        scales = [BLENDER_SCALE]+[[1, 1, 1]]*24
        clips = [('LINEAR', [0, 1], [[1, 1, 1.00009]]*2),
                 ('CUBICSPLINE', [0, 2], [[0, 0, 0], [1, 1, 1], [0, 0, .00012],
                                          [0, 0, -.00012], [1, 1, 1], [0, 0, 0]])]
        for clip in clips:
            with self.subTest(interpolation=clip[0]):
                path = self.chain(scales, turns=[0]*24+[.8], clip=clip, all_scales=True)
                with self.assertRaises(RigError) as caught:load_character_model(path)
                self.assertEqual(caught.exception.report['code'], 'RIG_SHEAR')

    def test_repaired_child_translation_curves_keep_source_positions(self):
        rest = [0, 0, 1000]
        for interpolation in ('STEP', 'LINEAR', 'CUBICSPLINE'):
            for unit in (.01, 1.):
                with self.subTest(interpolation=interpolation, unit=unit):
                    keys = ([0, 0, 0], rest, [2, -3, 4], [-1, 2, 3], rest, [0, 0, 0]) if interpolation == 'CUBICSPLINE' else [rest, rest]
                    path = self.chain([[1, 1, 1.00009], [1, 1, 1]], child_translation=rest,
                                      translation_clip=(interpolation, [0, 2], keys))
                    model = load_character_model(path, scale=unit)
                    track = model.clips['move']['tracks'][0]
                    original = dict(track, values=[rest, rest])
                    if interpolation == 'CUBICSPLINE':
                        original.update(in_tangents=[keys[0], keys[3]], out_tangents=[keys[2], keys[5]])
                    parent = node_matrix(read_document(path)['nodes'][0])
                    child = self.bones(model)[1]['id']
                    for time in np.linspace(0, 2, 9):
                        pose = {'bones': {child: {'translation': evaluate_track(track, time).tolist()}}}
                        actual = evaluate_fk(model.skeleton, pose)[child][:3, 3]
                        expected = (parent[:3, :3] @ evaluate_track(original, time) + parent[:3, 3])*unit
                        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8*max(1, unit))

    def test_repaired_child_translation_with_animated_parent_axes_is_refused(self):
        for interpolation in ('STEP', 'LINEAR', 'CUBICSPLINE'):
            rest = [0, 0, 1000]
            keys = [[0, 0, 0], rest, [0, 0, 0]]*2 if interpolation == 'CUBICSPLINE' else [rest]*2
            path = self.chain([BLENDER_SCALE, [1, 1, 1]],
                              clip=('LINEAR', [0, 1], [BLENDER_SCALE]*2),
                              translation_clip=(interpolation, [0, 1], keys), child_translation=rest)
            with self.subTest(interpolation=interpolation), self.assertRaises(RigError) as caught:
                load_character_model(path)
            self.assertEqual(caught.exception.report['code'], 'RIG_SHEAR')
            self.assertIn('joint displacement limit', str(caught.exception))

    def test_unkeyed_joint_displacement_is_checked_throughout_the_chain(self):
        noisy = [1, 1, 1.00009]
        unit = [1, 1, 1]
        clip = ('LINEAR', [0, 1], [unit]*2)
        # One short omitted offset stays inside 0.1 mm, but two together do not.
        offset = [0, 0, .1]
        for lengths, unit_scale, refused in ((2, 40, True), (2, 12, False), (3, 12, True)):
            with self.subTest(bones=lengths, unit_scale=unit_scale):
                path = self.chain([noisy]+[unit]*(lengths-1), turns=[0]*(lengths-1)+[.8], clip=clip, offset=offset)
                shift = offset[2]*unit_scale*(noisy[2]/np.mean(noisy)-1)
                self.assertEqual(shift*(lengths-1) > .0001, refused)
                if refused:
                    with self.assertRaises(RigError) as caught:
                        load_character_model(path, scale=unit_scale)
                    self.assertEqual(caught.exception.report['code'], 'RIG_SHEAR')
                    self.assertIn('joint displacement limit', str(caught.exception))
                else:
                    model = load_character_model(path, scale=unit_scale)
                    track = model.clips['move']['tracks'][0]
                    child = self.bones(model)[-1]['id']
                    pose = {'bones': {track['target']: {'scale': evaluate_track(track, .5).tolist()}}}
                    head = evaluate_fk(model.skeleton, pose)[child][:3, 3]
                    np.testing.assert_allclose(head, np.asarray(offset)*unit_scale*lengths+[0, 0, shift],
                                               atol=1e-10, rtol=0)


class RigMalformedGltfTests(unittest.TestCase):
    def setUp(self):
        import struct
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fixture = ROOT/'examples/rig-3d/robotic/exports/character.glb'
        data = self.fixture.read_bytes()
        size = struct.unpack_from('<I', data, 12)[0]
        self.document = json.loads(data[20:20+size])
        self.rest = data[20+size:]

    def write_changed(self, change, extension='glb'):
        import base64
        import copy
        import struct
        doc = copy.deepcopy(self.document)
        change(doc)
        path = self.root/('changed.'+extension)
        if extension == 'gltf':
            binary_size = struct.unpack_from('<I', self.rest)[0]
            doc['buffers'][0]['uri'] = 'data:application/octet-stream;base64,' + base64.b64encode(
                self.rest[8:8+binary_size]).decode('ascii')
            path.write_text(json.dumps(doc), encoding='utf-8')
        else:
            text = json.dumps(doc).encode('utf-8')
            text += b' ' * (-len(text) % 4)
            path.write_bytes(b'glTF'+struct.pack('<III', 2, 20+len(text)+len(self.rest), len(text))
                             +b'JSON'+text+self.rest)
        return path

    def test_six_independent_malformed_values_and_valid_fixture(self):
        cases = [
            ('node', lambda d: d['nodes'].__setitem__(7, []), 'AttributeError'),
            ('mesh', lambda d: d['meshes'].__setitem__(0, 1.5), 'AttributeError'),
            ('children', lambda d: d['nodes'][0].update(children=None), 'TypeError'),
            ('translation', lambda d: d['nodes'][0].update(translation=[0, 0, 'x']), 'ValueError'),
            ('scale', lambda d: d['nodes'][0].update(scale=[10**400, 1, 1]), 'OverflowError'),
            ('sampler', lambda d: d['animations'][2]['samplers'].__setitem__(0, {}), 'KeyError'),
        ]
        self.assertTrue(load_character_model(self.fixture).clips)
        for extension in ('glb', 'gltf'):
            for name, change, error_type in cases:
                with self.subTest(extension=extension, case=name):
                    path = self.write_changed(change, extension)
                    with self.assertRaises(RigError) as caught:
                        load_character_model(path)
                    self.assertEqual(caught.exception.report['code'], 'RIG_GLTF_DECODE')
                    self.assertIn(error_type, str(caught.exception))
                    self.assertNotIn(str(self.root), str(caught.exception))

    def test_decoder_preserves_typed_and_resource_failures(self):
        from unittest.mock import patch
        typed = RigError('RIG_EXISTING', 'existing diagnostic')
        for error in (typed, OSError('disk failure'), MemoryError('resource exhaustion')):
            with self.subTest(error=type(error).__name__), patch('rig_import._gltf_model', side_effect=error):
                with self.assertRaises(type(error)) as caught:
                    load_character_model(self.fixture)
                self.assertIs(caught.exception, error)

    def test_cli_error_does_not_publish_changes(self):
        import shutil
        import subprocess
        import sys
        run = self.root/'robotic'
        shutil.copytree(ROOT/'examples/rig-3d/robotic', run)
        path = self.write_changed(lambda d: d['nodes'].__setitem__(7, []))
        def snapshot():
            return {str(p.relative_to(run)): p.read_bytes() for p in run.rglob('*') if p.is_file()}
        before = snapshot()
        result = subprocess.run([sys.executable, str(ROOT/'scripts/rig.py'), 'animation-import',
                                 '--run-dir', str(run), '--source', str(path)],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        output = json.loads(result.stdout)
        self.assertFalse(output['ok'])
        self.assertEqual(output['error']['code'], 'RIG_GLTF_DECODE')
        self.assertIn('AttributeError', output['error']['message'])
        self.assertNotIn(str(self.root), output['error']['message'])
        self.assertNotIn('Traceback', result.stdout+result.stderr)
        self.assertEqual(snapshot(), before)

    def test_malformed_document_corpus_returns_model_or_typed_error(self):
        # Each mutation starts from the same valid animated model.
        cases = []
        for section in ('nodes', 'meshes', 'skins', 'accessors', 'animations'):
            for value in (None, [], 1.5, 'invalid', {}):
                cases.append((section, value))
        for value in (None, [], 1.5, 'invalid', {'hatchBone': []}):
            cases.append(('extras', value))
        for section, value in cases:
            def change(doc):
                if section == 'extras':
                    doc['nodes'][0]['extras'] = value
                else:
                    doc[section][0] = value
            with self.subTest(section=section, value=value):
                try:
                    load_character_model(self.write_changed(change))
                except RigError:
                    pass


class QuantizedRotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def source(self, component, interpolation, keys, *, path='rotation', normalized=True):
        builder = GltfBuilder()
        position = builder.accessor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], 'VEC3', bounds=True)
        times = builder.accessor([0, 1], 'SCALAR', bounds=True)
        output = builder.accessor(keys, 'VEC4' if path == 'rotation' else 'VEC3', component)
        if normalized:
            builder.json['accessors'][output]['normalized'] = True
        builder.json.update(meshes=[dict(primitives=[dict(attributes=dict(POSITION=position))])],
                            nodes=[dict(mesh=0)], scenes=[dict(nodes=[0])],
                            animations=[dict(samplers=[dict(input=times, output=output, interpolation=interpolation)],
                                             channels=[dict(sampler=0, target=dict(node=0, path=path))])])
        source = self.root/'source.glb'
        builder.write(source)
        return source

    def test_normalized_rotations_roundtrip_and_cubic_tangents(self):
        from rig_animation import evaluate_animation, validate_animation
        from rig_gltf import export_gltf
        for component, maximum, signed in ((5120, 127, True), (5121, 255, False),
                                           (5122, 32767, True), (5123, 65535, False)):
            for interpolation in ('LINEAR', 'STEP', 'CUBICSPLINE'):
                with self.subTest(component=component, interpolation=interpolation):
                    original = np.array([(-1 if signed else 1), 1, 1, 2])/np.sqrt(7)
                    encoded = np.rint(original*maximum).astype(int)
                    values = np.array([[0, 0, 0, maximum], encoded])
                    tangents = np.array([[0, 1, 2, 3], [4, 5, 6, 7],
                                         [8, 9, 10, 11], [12, 13, 14, 15]])
                    if signed:
                        tangents[0, 0] = -3
                    rows = np.array([tangents[0], values[0], tangents[1],
                                     tangents[2], values[1], tangents[3]]) if interpolation == 'CUBICSPLINE' else values
                    source = self.source(component, interpolation, rows)
                    rig = create_run(source, self.root/f'run-{component}-{interpolation}')
                    clip = next(iter(rig.clips.values()))
                    track = clip['tracks'][0]
                    validate_animation(rig, clip)
                    decoded = encoded/maximum
                    expected = decoded/np.linalg.norm(decoded)
                    np.testing.assert_allclose(track['values'][1], expected, atol=1e-12)
                    pose = evaluate_animation(rig, clip, 1)['pose']
                    np.testing.assert_allclose(pose['bones'][track['target']]['rotation'], expected, atol=1e-12)
                    if interpolation == 'CUBICSPLINE':
                        np.testing.assert_array_equal(track['in_tangents'], tangents[[0, 2]]/maximum)
                        np.testing.assert_array_equal(track['out_tangents'], tangents[[1, 3]]/maximum)
                    out = self.root/f'export-{component}-{interpolation}.glb'
                    export_gltf(rig, out, bake=False)
                    imported = load_character_model(out)
                    exported_track = next(iter(imported.clips.values()))['tracks'][0]
                    np.testing.assert_allclose(exported_track['values'][1], expected, atol=1e-7)

    def test_invalid_rotation_keys_and_nonrotation_control(self):
        from rig_animation import evaluate_animation
        for component, maximum in ((5120, 127), (5121, 255), (5122, 32767), (5123, 65535)):
            for bad in ([0, 0, 0, 0], [0, 0, 0, maximum//2], [0, 0, 0, maximum-2]):
                with self.subTest(component=component, bad=bad):
                    source = self.source(component, 'LINEAR', [[0, 0, 0, maximum], bad])
                    with self.assertRaises(RigError) as caught:
                        rig = create_run(source, self.root/f'bad-{component}-{bad[-1]}')
                        evaluate_animation(rig, next(iter(rig.clips.values())), .5)
                    self.assertEqual(caught.exception.report['code'], 'RIG_QUATERNION')
        source = self.source(5126, 'LINEAR', [[0, 0, 0, 1], [0, 0, 0, .99]], normalized=False)
        with self.assertRaises(RigError) as caught:
            rig = create_run(source, self.root/'bad-float')
            evaluate_animation(rig, next(iter(rig.clips.values())), .5)
        self.assertEqual(caught.exception.report['code'], 'RIG_QUATERNION')
        key = np.array([1, 1, 1, 2])/np.sqrt(7)
        source = self.source(5126, 'LINEAR', [[0, 0, 0, 1], key], normalized=False)
        rig = create_run(source, self.root/'valid-float')
        clip = next(iter(rig.clips.values()))
        evaluate_animation(rig, clip, .5)
        np.testing.assert_array_equal(clip['tracks'][0]['values'][1], key.astype(np.float32).astype(float))
        source = self.source(5121, 'LINEAR', [[0, 0, 0], [10, 20, 30]], path='translation')
        rig = create_run(source, self.root/'translation')
        track = next(iter(rig.clips.values()))['tracks'][0]
        np.testing.assert_allclose(track['values'], np.array([[0, 0, 0], [10, 20, 30]])/255)
