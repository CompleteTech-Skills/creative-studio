"""Tests require actual vertex movement and reject removed/corrupt bindings."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest
import numpy as np

from test_rig_math import chain_skeleton
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError
from rig_geometry import connected_components, deformation_metrics, seam_links
from rig_math import axis_angle
from rig_models import Geometry, Mesh, RigAsset, SkinWeights, load_geometry, load_weights, save_geometry, save_weights
from rig_skeleton import evaluate_fk, neutral_pose, rotate_bone, skeleton_from_heads
from rig_skinning import (copy_weights, edit_weights, evaluate_deformation, generate_skin_weights,
                          smooth_weights, validate_skin)


def test_geometry():
    return Geometry([Mesh('strip', np.array([[.1, 0, 0], [-.1, 0, 0], [.1, 2, 0], [-.1, 2, 0.]]),
                          np.array([[0, 1, 2], [1, 3, 2]]))], [dict(name='fixture')])


def bound_fixture():
    skeleton = chain_skeleton(2);geometry = test_geometry()
    world = evaluate_fk(skeleton)
    skin = SkinWeights('strip', ['b0', 'b1'], np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.uint16),
                       np.array([[1, 0, 0, 0.]]*4), np.array([np.linalg.inv(world['b0']), np.linalg.inv(world['b1'])]))
    return RigAsset({'skeleton': skeleton}, geometry, {'strip': skin})


def pruning_fixture():
    """Ten actual segments: three near and seven equally farther away.

    Unit segments give sigma=.3. Moving a parallel segment by
    .3*sqrt(2*log(2)) halves its Gaussian score at every fixture vertex.
    Thus the near:far scores are 2:1, independent of the common Z offset.
    The expected retained ratios below are hand-derived from those scores.
    """
    offset = .3*math.sqrt(2*math.log(2))
    specs = [dict(id='root', role='root', parent=None, head=[0, -1, 0],
                  tail=[0, 0, 0], deform=False)]
    for i in range(10):
        x = 0 if i in (1, 4, 8) else offset
        specs.append(dict(id=f'j{i}', role=f'part-{i}', parent='root',
                          head=[x, 0, 0], tail=[x, 1, 0], deform=True))
    skeleton = skeleton_from_heads(specs, source='procedural-fixture',
                                   reference='Analytic pruning fixture', confidence=1.)
    geometry = Geometry([Mesh('pruning', np.array([[0, .2, 0], [0, .8, 0], [0, .5, .1]]),
                              np.array([[0, 1, 2]]))], [dict(name='fixture')])
    return geometry, skeleton


class RigSkinningTests(unittest.TestCase):
    def test_known_pivot_rotation_moves_real_vertices(self):
        rig = bound_fixture()
        pose = rotate_bone(rig.skeleton, neutral_pose(rig.skeleton), 'b1', axis_angle([0, 0, 1], math.pi/2))
        vertices = evaluate_deformation(rig, pose)['strip']['positions']
        np.testing.assert_allclose(vertices[2], [-1, 1.1, 0], atol=1e-12)
        np.testing.assert_allclose(vertices[:2], rig.geometry.meshes[0].positions[:2], atol=1e-12)
        self.assertGreater(np.linalg.norm(vertices-rig.geometry.meshes[0].positions), 1)

    def test_bind_pose_reconstructs_geometry(self):
        rig = bound_fixture();report = validate_skin(rig.weights['strip'], rig.geometry.meshes[0], rig.skeleton)
        self.assertLess(report['inverse_bind_max_error'], 1e-12)
        np.testing.assert_allclose(evaluate_deformation(rig)['strip']['positions'], rig.geometry.meshes[0].positions)

    def test_removed_skin_and_zero_weights_cannot_pass(self):
        rig = bound_fixture();rig.weights = {}
        with self.assertRaises(RigError):evaluate_deformation(rig)
        rig = bound_fixture();rig.weights['strip'].weights[:] = 0
        with self.assertRaises(RigError):validate_skin(rig.weights['strip'], rig.geometry.meshes[0], rig.skeleton)

    def test_wrong_joint_matrix_nonfinite_and_negative_weights_fail(self):
        for change in (lambda s:s.indices.__setitem__((0, 0), 9),
                       lambda s:s.weights.__setitem__((0, 0), -.1),
                       lambda s:s.weights.__setitem__((0, 0), np.nan),
                       lambda s:s.inverse_bind.__setitem__((0, 0, 3), 1)):
            rig = bound_fixture();change(rig.weights['strip'])
            with self.assertRaises(RigError):validate_skin(rig.weights['strip'], rig.geometry.meshes[0], rig.skeleton)

    def test_diffusion_distance_rigid_and_locked_manual_weights(self):
        geometry = test_geometry();skeleton = chain_skeleton(2)
        for method in ('distance', 'diffusion', 'rigid'):
            weights = generate_skin_weights(geometry, skeleton, method=method)
            self.assertLess(validate_skin(weights['strip'], geometry.meshes[0], skeleton)['weight_sum_max_error'], 1e-12)
        weight = edit_weights(weights['strip'], {0: {'b1': 1}})
        updated = generate_skin_weights(geometry, skeleton, previous={'strip': weight})['strip']
        self.assertEqual(updated.joints[int(updated.indices[0, 0])], 'b1')
        self.assertEqual(updated.locked.tolist(), [0])
        copied = copy_weights(updated, {1: 0})
        smoothed = smooth_weights(geometry.meshes[0], copied)
        np.testing.assert_allclose(smoothed.weights[0], copied.weights[0])

    def test_actual_morph_delta_is_applied_before_skinning(self):
        rig = bound_fixture();mesh = rig.geometry.meshes[0]
        delta = np.zeros_like(mesh.positions);delta[:, 2] = .4
        mesh.morphs['expression'] = {'POSITION': delta}
        pose = neutral_pose(rig.skeleton);pose['morphs'] = {'strip': {'expression': .5}}
        np.testing.assert_allclose(evaluate_deformation(rig, pose)['strip']['positions'][:, 2], [.2]*4)

    def test_portable_binary_roundtrip_and_tamper_detection(self):
        rig = bound_fixture()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            descriptor = save_geometry(root, rig.geometry)
            duplicate = save_geometry(root, rig.geometry)
            self.assertEqual(descriptor, duplicate)
            np.testing.assert_allclose(load_geometry(root, descriptor).meshes[0].positions, rig.geometry.meshes[0].positions)
            descriptor = save_weights(root, rig.weights['strip'])
            np.testing.assert_allclose(load_weights(root, descriptor).weights, rig.weights['strip'].weights)
            (root/descriptor['data']['path']).write_bytes(b'corrupt')
            with self.assertRaises(RigError):load_weights(root, descriptor)


    def test_real_top_four_and_eight_pruning_has_expected_ratios_and_stable_ties(self):
        geometry, skeleton = pruning_fixture()
        for width, expected_indices, scores in (
            (4, [1, 4, 8, 0], [2, 2, 2, 1]),
            (8, [1, 4, 8, 0, 2, 3, 5, 6], [2, 2, 2, 1, 1, 1, 1, 1]),
        ):
            with self.subTest(influences=width):
                limits = {**DEFAULT_LIMITS, 'influences': width}
                skin = generate_skin_weights(geometry, skeleton, method='distance', limits=limits)['pruning']
                expected = np.array(scores, dtype=float)/sum(scores)
                np.testing.assert_array_equal(skin.indices, np.tile(expected_indices, (3, 1)))
                np.testing.assert_allclose(skin.weights, np.tile(expected, (3, 1)), atol=1e-12)
                self.assertTrue(np.all(np.count_nonzero(skin.weights, axis=1) == width))
                self.assertLess(validate_skin(skin, geometry.meshes[0], skeleton, limits)['weight_sum_max_error'], 1e-12)
                rig = RigAsset({'skeleton': skeleton}, geometry, {'pruning': skin})
                np.testing.assert_allclose(evaluate_deformation(rig)['pruning']['positions'],
                                           geometry.meshes[0].positions, atol=1e-12)
                self.assertEqual(skin.joints, [f'j{i}' for i in range(10)])

    def test_diffusion_candidate_boundary_and_memory_fallback_are_deterministic(self):
        geometry = test_geometry()
        for count in (64, 65):
            # Coincident segments have equal scores; stable ties select the first four.
            specs = [dict(id=f'b{i}', role=f'part-{i}', parent='b0' if i else None,
                          head=[0, 0, 0], tail=[0, 1, 0]) for i in range(count)]
            skeleton = skeleton_from_heads(specs)
            for method in ('auto', 'diffusion', 'segmented'):
                with self.subTest(candidates=count, method=method):
                    first = generate_skin_weights(geometry, skeleton, method=method)['strip']
                    second = generate_skin_weights(geometry, skeleton, method=method)['strip']
                    self.assertEqual(first.method, 'diffusion' if count == 64 else 'distance')
                    if count == 64:
                        self.assertIsNone(first.fallback_reason)
                    else:
                        self.assertIn('bound', first.fallback_reason)
                        self.assertIn('segment-distance', first.fallback_reason)
                    self.assertEqual(first.fallback_reason, second.fallback_reason)
                    np.testing.assert_array_equal(first.indices, np.tile([0, 1, 2, 3], (4, 1)))
                    np.testing.assert_allclose(first.weights, .25, atol=1e-12)
                    np.testing.assert_array_equal(first.indices, second.indices)
                    np.testing.assert_array_equal(first.weights, second.weights)
                    self.assertLess(validate_skin(first, geometry.meshes[0], skeleton)['weight_sum_max_error'], 1e-12)
                    if count == 65 and method == 'diffusion':
                        with tempfile.TemporaryDirectory() as directory:
                            descriptor = save_weights(Path(directory), first)
                            restored = load_weights(Path(directory), descriptor)
                            self.assertEqual(restored.fallback_reason, first.fallback_reason)
                            self.assertEqual(restored.method, 'distance')
                            np.testing.assert_array_equal(restored.weights, first.weights)
        # Geometry needs 384 estimated bytes; the two-candidate diffusion estimate
        # is 240 bytes. A 400-byte budget admits geometry but forces fallback.
        geometry, skeleton = pruning_fixture()
        geometry.meshes[0].region = 'unused-semantic-label'
        regions = {'pruning': ['j1', 'j4']}
        limits = {**DEFAULT_LIMITS, 'memory_bytes': 400}
        fallback = generate_skin_weights(geometry, skeleton, method='diffusion',
                                         regions=regions, limits=limits)['pruning']
        self.assertEqual(fallback.method, 'distance')
        self.assertIn('bound', fallback.fallback_reason)
        np.testing.assert_array_equal(fallback.indices[:, :2], np.tile([1, 4], (3, 1)))
        np.testing.assert_allclose(fallback.weights, np.tile([.5, .5, 0, 0], (3, 1)), atol=1e-12)

    def test_disconnected_islands_and_isolated_vertex_keep_independent_weights(self):
        skeleton = chain_skeleton(2)
        lower = np.array([[.1, 0, 0], [-.1, 0, 0], [0, .2, .1]])
        upper = lower + [0, 1.8, 0]
        mesh = Mesh('islands', np.vstack([lower, upper, [0, 1, .2]]),
                    np.array([[0, 1, 2], [3, 4, 5]]))
        geometry = Geometry([mesh], [dict(name='fixture')])
        original = deepcopy(geometry)
        skin = generate_skin_weights(geometry, skeleton, method='diffusion', iterations=8)['islands']
        self.assertEqual(skin.method, 'diffusion')
        self.assertIsNone(skin.fallback_reason)
        for start, points in ((0, lower), (3, upper)):
            part = Geometry([Mesh('part', points, np.array([[0, 1, 2]]))], geometry.materials)
            separate = generate_skin_weights(part, skeleton, method='diffusion', iterations=8)['part']
            np.testing.assert_array_equal(skin.indices[start:start+3], separate.indices)
            np.testing.assert_allclose(skin.weights[start:start+3], separate.weights, atol=1e-12)
        # The isolated midpoint is equidistant from both bones and has no neighbours.
        np.testing.assert_allclose(skin.weights[6], [.5, .5, 0, 0], atol=1e-12)
        self.assertLess(validate_skin(skin, mesh, skeleton)['weight_sum_max_error'], 1e-12)
        np.testing.assert_array_equal(mesh.positions, original.meshes[0].positions)
        np.testing.assert_array_equal(mesh.triangles, original.meshes[0].triangles)
        rig = RigAsset({'skeleton': skeleton}, geometry, {'islands': skin})
        np.testing.assert_allclose(evaluate_deformation(rig)['islands']['positions'], mesh.positions, atol=1e-12)

    def test_smoothing_preserves_isolated_vertices_at_full_strength_and_smooths_edges(self):
        rig = bound_fixture()
        mesh = Mesh('strip', np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 2, 0.]]),
                    np.array([[0, 1, 2]]))
        skin = edit_weights(rig.weights['strip'],
                            {0: {'b0': 1}, 1: {'b1': 1}, 2: {'b1': 1},
                             3: {'b0': 3, 'b1': 1}}, lock=False)
        before = deepcopy(skin)
        for strength in (.3, 1.):
            with self.subTest(strength=strength):
                smoothed = smooth_weights(mesh, skin, iterations=1, strength=strength)
                validate_skin(smoothed, mesh, rig.skeleton)
                actual = np.zeros((4, 2))
                for vertex in range(4):
                    for joint, weight in zip(smoothed.indices[vertex], smoothed.weights[vertex]):
                        actual[vertex, joint] += weight
                np.testing.assert_allclose(actual,
                    [[1-strength, strength], [.5*strength, 1-.5*strength],
                     [.5*strength, 1-.5*strength], [.75, .25]], atol=1e-12)
                np.testing.assert_array_equal(skin.indices, before.indices)
                np.testing.assert_array_equal(skin.weights, before.weights)
        # Manual locks are authoritative even when connected neighbours differ.
        locked = edit_weights(skin, {0: {'b0': 1}})
        smoothed = smooth_weights(mesh, locked, iterations=2, strength=1)
        np.testing.assert_array_equal(smoothed.indices[0], locked.indices[0])
        np.testing.assert_array_equal(smoothed.weights[0], locked.weights[0])
        np.testing.assert_array_equal(smoothed.weights[3], skin.weights[3])

    def test_eight_influence_manual_locks_survive_regeneration_and_missing_joint_fails(self):
        geometry, skeleton = pruning_fixture()
        limits = {**DEFAULT_LIMITS, 'influences': 8}
        skin = generate_skin_weights(geometry, skeleton, method='distance', limits=limits)['pruning']
        edited = edit_weights(skin, {0: {f'j{i}': i+1 for i in range(8)}}, max_influences=8)
        np.testing.assert_allclose(edited.weights[0], np.arange(8, 0, -1)/36, atol=1e-12)
        self.assertEqual(edited.locked.tolist(), [0])
        regenerated = generate_skin_weights(geometry, skeleton, method='diffusion',
                                             previous={'pruning': edited}, limits=limits)['pruning']
        np.testing.assert_array_equal(regenerated.indices[0], edited.indices[0])
        np.testing.assert_allclose(regenerated.weights[0], edited.weights[0], atol=1e-12)
        self.assertEqual(regenerated.locked.tolist(), [0])
        validate_skin(regenerated, geometry.meshes[0], skeleton, limits)
        # A removed joint must reject a retained manual edit, preserving the input.
        incompatible = deepcopy(skeleton)
        incompatible['bones'] = [b for b in incompatible['bones'] if b['id'] != 'j7']
        before = deepcopy(edited)
        with self.assertRaises(RigError) as caught:
            generate_skin_weights(geometry, incompatible, previous={'pruning': edited}, limits=limits)
        self.assertEqual(caught.exception.report['code'], 'RIG_WEIGHT_EDIT')
        np.testing.assert_array_equal(edited.weights, before.weights)
        np.testing.assert_array_equal(edited.indices, before.indices)

    def test_separate_semantic_rigid_parts_keep_materials_and_pivot_motion(self):
        skeleton = chain_skeleton(2)
        base = Mesh('base', np.array([[0, 0, 0], [1, 0, 0], [0, .5, 0.]]),
                    np.array([[0, 1, 2]]), material=0, region='b0')
        hinge = Mesh('hinge', np.array([[0, 1, 0], [1, 1, 0], [0, 2, 0.]]),
                     np.array([[0, 1, 2]]), material=1, region='b1')
        geometry = Geometry([base, hinge], [dict(name='base-metal'), dict(name='hinge-metal')])
        before = deepcopy(geometry)
        weights = generate_skin_weights(geometry, skeleton, method='segmented')
        self.assertEqual(set(weights), {'base', 'hinge'})
        rig = RigAsset({'skeleton': skeleton}, geometry, weights)
        pose = rotate_bone(skeleton, neutral_pose(skeleton), 'b1', axis_angle([0, 0, 1], math.pi/2))
        moved = evaluate_deformation(rig, pose)
        np.testing.assert_allclose(moved['base']['positions'], base.positions, atol=1e-12)
        np.testing.assert_allclose(moved['hinge']['positions'], [[0, 1, 0], [0, 2, 0], [-1, 1, 0]], atol=1e-12)
        self.assertEqual(geometry.materials, before.materials)
        for mesh, saved in zip(geometry.meshes, before.meshes):
            self.assertEqual((mesh.id, mesh.region, mesh.material), (saved.id, saved.region, saved.material))
            np.testing.assert_array_equal(mesh.positions, saved.positions)
            np.testing.assert_array_equal(mesh.triangles, saved.triangles)
            self.assertEqual(weights[mesh.id].method, 'rigid')
            np.testing.assert_allclose(weights[mesh.id].weights[:, 0], 1)
        del rig.weights['hinge']
        with self.assertRaises(RigError) as caught:
            evaluate_deformation(rig, pose)
        self.assertEqual(caught.exception.report['code'], 'RIG_MISSING_SKIN')


    def test_weighted_lbs_uses_literal_inverse_binds_in_skin_joint_order(self):
        rig = bound_fixture()
        skin = rig.weights['strip']
        # Both rest orientations are identity; b1's head is (0,1,0).
        skin.joints = ['b1', 'b0']
        skin.inverse_bind = np.array([
            [[1, 0, 0, 0], [0, 1, 0, -1], [0, 0, 1, 0], [0, 0, 0, 1]],
            np.eye(4),
        ], dtype=float)
        skin.indices[:] = [0, 1, 0, 0]
        skin.weights[:] = [.75, .25, 0, 0]
        validate_skin(skin, rig.geometry.meshes[0], rig.skeleton)
        np.testing.assert_allclose(evaluate_deformation(rig)['strip']['positions'],
                                   rig.geometry.meshes[0].positions, atol=1e-12)
        pose = rotate_bone(rig.skeleton, neutral_pose(rig.skeleton), 'b1',
                           axis_angle([0, 0, 1], math.pi/2))
        # .75*(-1,1.1,0) + .25*(.1,2,0), derived about pivot (0,1,0).
        np.testing.assert_allclose(evaluate_deformation(rig, pose)['strip']['positions'][2],
                                   [-.725, 1.325, 0], atol=1e-12)
        skin.inverse_bind = skin.inverse_bind[::-1].copy()
        with self.assertRaises(RigError) as caught:
            validate_skin(skin, rig.geometry.meshes[0], rig.skeleton)
        self.assertEqual(caught.exception.report['code'], 'RIG_BIND_MATRIX')


def box(low, high, *, flat=False):
    """A closed box with outward winding: 8 shared corners, or 24 for flat shading."""
    corners = np.array([[(low, high)[i >> k & 1][k] for k in range(3)] for i in range(8)], dtype=float)
    quads = np.array([[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]])
    if flat:
        corners, quads = corners[quads.ravel()], np.arange(24).reshape(6, 4)
    return corners, np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


def joined(name, *parts):
    offsets = np.cumsum([0]+[len(points) for points, _ in parts])
    return Mesh(name, np.concatenate([points for points, _ in parts]),
                np.concatenate([triangles+offset for (_, triangles), offset in zip(parts, offsets)]))


def face_meshes(name, points, _):
    """One mesh per face of a flat box, as a CAD exporter writes separate primitives."""
    return [Mesh(f'{name}-{i}', points[i*4:i*4+4], np.array([[0, 1, 2], [0, 2, 3]])) for i in range(6)]


class RigidPartTests(unittest.TestCase):
    def setUp(self):
        self.skeleton = chain_skeleton(2)

    def bind(self, *meshes, skeleton=None, **options):
        skeleton = skeleton or self.skeleton
        geometry = Geometry(list(meshes), [dict(name='fixture')])
        skins = generate_skin_weights(geometry, skeleton, method='rigid', **options)
        for mesh in meshes:
            self.assertEqual(skins[mesh.id].method, 'rigid')
            validate_skin(skins[mesh.id], mesh, skeleton, options.get('limits'))
        return geometry, skins

    def owner(self, skin):
        """The single bone of every vertex; fails on any blended vertex."""
        np.testing.assert_array_equal(skin.weights.max(axis=1), 1)
        np.testing.assert_array_equal(np.count_nonzero(skin.weights, axis=1), 1)
        rows = skin.indices[np.arange(len(skin.weights)), skin.weights.argmax(axis=1)]
        return [skin.joints[int(row)] for row in rows]

    def bend(self, geometry, skins):
        pose = rotate_bone(self.skeleton, neutral_pose(self.skeleton), 'b1', axis_angle([0, 0, 1], 1.))
        moved = evaluate_deformation(RigAsset({'skeleton': self.skeleton}, geometry, skins), pose)
        for mesh in geometry.meshes:
            report = deformation_metrics(mesh, moved[mesh.id]['positions'])
            self.assertAlmostEqual(report['max_edge_stretch'], 1, places=9)
            self.assertAlmostEqual(report['min_edge_ratio'], 1, places=9)
        return moved

    def test_each_disconnected_part_follows_one_bone_without_stretching(self):
        # Both parts reach across the joint at y=1, so a choice per vertex splits them.
        for flat in (False, True):
            with self.subTest(flat=flat):
                mesh = joined('arm', box([-.1, 0, -.1], [.1, 1.3, .1], flat=flat),
                              box([.3, .8, -.1], [.5, 2, .1], flat=flat))
                before = deepcopy(mesh)
                geometry, skins = self.bind(mesh)
                half = len(mesh.positions)//2
                self.assertEqual(self.owner(skins['arm']), ['b0']*half+['b1']*half)
                self.bend(geometry, skins)
                again = generate_skin_weights(geometry, self.skeleton, method='rigid')['arm']
                np.testing.assert_array_equal(again.indices, skins['arm'].indices)
                np.testing.assert_array_equal(mesh.positions, before.positions)
                np.testing.assert_array_equal(mesh.triangles, before.triangles)

    def test_split_faces_stay_together_and_touching_parts_stay_apart(self):
        # The parts share a whole face at y=1, where each border has four open uses.
        mesh = joined('arm', box([-.1, 0, -.1], [.1, 1, .1], flat=True), box([-.1, 1, -.1], [.1, 2, .1], flat=True))
        self.assertEqual(len(connected_components(mesh)), 12)
        geometry, skins = self.bind(mesh)
        self.assertEqual(self.owner(skins['arm']), ['b0']*24+['b1']*24)
        self.bend(geometry, skins)
        # Cut the upper part's faces along the other diagonal: the two contact faces
        # then lie in one plane only up to rounding.
        triangles = mesh.triangles.copy()
        triangles[12:] = [[4*i+k for k in row] for row in ([1, 2, 3], [1, 3, 0]) for i in range(6, 12)]
        corners, place = np.unique(mesh.positions, axis=0, return_inverse=True)
        for angle in np.arange(12)*.55:
            cos, sin = math.cos(angle), math.sin(angle)
            turn = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]])
            # A small part far from the origin stored as float32, like an imported model.
            points = (corners @ turn.T*.05+[3, -2, 5]).astype(np.float32).astype(float)
            moved = Mesh('arm', points[place.reshape(-1)], triangles)
            parts = connected_components(moved, seam_links(moved))
            self.assertEqual([part.tolist() for part in parts], [list(range(24)), list(range(24, 48))])

    def test_a_part_stored_as_one_mesh_per_face_keeps_one_bone(self):
        meshes = [*face_meshes('lower', *box([-.1, 0, -.1], [.1, 1.3, .1], flat=True)),
                  *face_meshes('upper', *box([.3, .8, -.1], [.5, 2, .1], flat=True))]
        geometry, skins = self.bind(*meshes)
        for mesh in meshes:
            self.assertEqual(set(self.owner(skins[mesh.id])), {'b0' if mesh.id.startswith('lower') else 'b1'})
        moved = self.bend(geometry, skins)
        # Corners that three faces share must still meet after the bend.
        for name in ('lower', 'upper'):
            rest = np.concatenate([mesh.positions for mesh in meshes if mesh.id.startswith(name)])
            posed = np.concatenate([moved[mesh.id]['positions'] for mesh in meshes if mesh.id.startswith(name)])
            for corner in np.unique(rest, axis=0):
                meeting = posed[(rest == corner).all(axis=1)]
                self.assertEqual(len(meeting), 3)
                np.testing.assert_allclose(meeting, meeting[[0]*3], atol=1e-12)

    def test_dense_tessellation_at_one_end_does_not_move_the_choice(self):
        # Ninety extra points in the top face pull the vertex mean past the joint at
        # y=1. The solid does not change: its surface centroid stays at y=.65.
        points, triangles = box([-.1, 0, -.1], [.1, 1.3, .1])
        top = [i for i, face in enumerate(triangles) if (points[face, 1] == 1.3).all()]
        self.assertEqual(len(top), 2)
        points, triangles = list(points), [list(face) for face in triangles]
        for _ in range(45):
            for face in top:
                a, b, c = triangles[face]
                points.append((points[a]+points[b]+points[c])/3)
                new = len(points)-1
                triangles[face] = [a, b, new]
                triangles.extend([[b, c, new], [c, a, new]])
        mesh = Mesh('arm', np.array(points), np.array(triangles))
        self.assertGreater(mesh.positions[:, 1].mean(), 1.1)
        _, skins = self.bind(mesh)
        self.assertEqual(set(self.owner(skins['arm'])), {'b0'})

    def test_equal_distance_uses_the_first_bone_despite_rounding(self):
        for middle, bone in ((1, 'b0'), (1+1e-8, 'b0'), (1-1e-8, 'b0'), (1.001, 'b1')):
            with self.subTest(middle=middle):
                mesh = joined('visor', box([-.1, middle-.5, -.1], [.1, middle+.5, .1]))
                self.assertEqual(set(self.owner(self.bind(mesh)[1]['visor'])), {bone})

    def test_regions_limit_the_candidates_and_separate_touching_meshes(self):
        skeleton = chain_skeleton(3)
        low = joined('low', box([-.1, 0, -.1], [.1, .9, .1]))
        _, skins = self.bind(low, skeleton=skeleton, regions={'low': ['b2', 'b1']})
        self.assertEqual(set(self.owner(skins['low'])), {'b1'})
        low.region = 'b2'
        self.assertEqual(set(self.owner(self.bind(low, skeleton=skeleton)[1]['low'])), {'b2'})
        # Two open sheets share the edge at y=1.2 exactly, so together they are one part.
        def sheet(name, bottom, top):
            return Mesh(name, np.array([[0, bottom, 0], [.2, bottom, 0], [.2, top, 0], [0, top, 0.]]),
                        np.array([[0, 1, 2], [0, 2, 3]]))
        sheets = [sheet('one', 0, 1.2), sheet('two', 1.2, 2.8)]
        for regions, expected in ((None, ['b1', 'b1']), ({'one': ['b0', 'b1']}, ['b0', 'b1'])):
            with self.subTest(regions=regions):
                skins = self.bind(*sheets, skeleton=skeleton, regions=regions)[1]
                self.assertEqual([self.owner(skins[mesh.id]) for mesh in sheets], [[bone]*4 for bone in expected])

    def test_manual_locks_win_inside_a_part_with_eight_influences(self):
        limits = {**DEFAULT_LIMITS, 'influences': 8}
        mesh = joined('arm', box([-.1, 0, -.1], [.1, 1.3, .1]), box([.3, .8, -.1], [.5, 2, .1]))
        _, skins = self.bind(mesh, limits=limits)
        self.assertEqual(skins['arm'].weights.shape, (16, 8))
        previous = {'arm': edit_weights(skins['arm'], {3: {'b0': 1, 'b1': 3}, 9: {'b0': 1}})}
        again = generate_skin_weights(Geometry([mesh], [dict(name='fixture')]), self.skeleton,
                                      method='rigid', previous=previous, limits=limits)['arm']
        self.assertEqual(again.locked.tolist(), [3, 9])
        np.testing.assert_allclose(again.weights[3, :2], [.75, .25])
        free = [i for i in range(16) if i != 3]
        again.weights, again.indices = again.weights[free], again.indices[free]
        self.assertEqual(self.owner(again), ['b0']*7+['b1', 'b0']+['b1']*6)

    def test_loose_vertices_and_parts_without_area_use_their_vertex_mean(self):
        points, triangles = box([-.1, 0, -.1], [.1, .8, .1])
        line = np.array([[.5, 1.2, 0], [.5, 1.5, 0], [.5, 1.9, 0]])
        mesh = Mesh('arm', np.vstack([points, line, [0, 1.7, 0], [0, .1, 0]]), np.vstack([triangles, [[8, 9, 10]]]))
        self.assertEqual(self.owner(self.bind(mesh)[1]['arm']), ['b0']*8+['b1']*4+['b0'])

    def test_unclear_seams_are_left_open(self):
        self.assertEqual(seam_links(Mesh('none', np.zeros((3, 3)), np.zeros((0, 3), dtype=int))).shape, (0, 2))
        # Closed indexed parts have no open edge, so touching ones cannot join.
        self.assertEqual(len(seam_links(joined('two', box([0, 0, 0], [1, 1, 1]), box([0, 1, 0], [1, 2, 1])))), 0)
        # An edge without length is no seam, though both triangles meet there.
        point, zero = [0, 0, 0], [-0., -0., -0.]
        pinched = Mesh('pinched', np.array([point, zero, [1, 0, 0], point, zero, [0, 1, 0.]]), np.arange(6).reshape(-1, 3))
        self.assertEqual(len(connected_components(pinched, seam_links(pinched))), 2)
        # Sheets around one edge: same winding gives no inside to follow, alternating
        # winding pairs neighbours, a third sheet stays out of a clear pair, and more
        # than 64 sheets are not examined.
        for count, alternate, links in ((3, False, 0), (3, True, 2), (4, True, 4), (64, True, 64), (66, True, 0)):
            with self.subTest(count=count):
                angles = np.arange(count)*2*math.pi/count
                points = np.concatenate([[[0, 0, 0], [0, 0, 1], [math.cos(a), math.sin(a), 0]] for a in angles])
                triangles = np.arange(3*count).reshape(-1, 3)
                if alternate:
                    triangles[1::2] = triangles[1::2, ::-1]
                self.assertEqual(len(seam_links(Mesh('fan', points, triangles))), links)
