import unittest
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import rig_test_helpers  # Adds the scripts directory to the module path.
from rig_models import Geometry, Mesh, SkinWeights
from rig_skinning import deform_mesh
from cage_deform import bind_cage, deform_with_cage


def mesh(p, t):
    return Mesh('mesh', np.array(p, dtype=float), np.array(t, dtype=int))


def active_shape(target):
    count = len(target.positions)
    skin = SkinWeights(target.id, ['root'], np.zeros((count, 1), dtype=int),
                       np.ones((count, 1)), np.eye(4)[None])
    return deform_mesh(target, skin, {'root': np.eye(4)})


def tetra():
    return mesh([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],
                [[0,2,1],[0,1,3],[0,3,2],[1,2,3]])


def box():
    return mesh([[0,0,0],[1,0,0],[1,1,0],[0,1,0],
                 [0,0,1],[1,0,1],[1,1,1],[0,1,1]],
                [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                 [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])


def center_slopes():
    # Differentiate the box weights along X at a well-resolved scale.
    # A unit slide on a box of radius 2**56 is in this linear limit.
    unit = box()
    unit.positions = 2*unit.positions - 1

    def slopes(step):
        samples = mesh([[-step,0,0], [step,0,0]], [])
        left, right = bind_cage(samples, unit).weights
        return (right - left) / (2*step)

    return (4*slopes(2**-10) - slopes(2**-9)) / 3


class CageTests(unittest.TestCase):
    def test_float64_precision_at_distant_integer_origin(self):
        origin = np.array([2**54, 0, 0], dtype=np.int64)
        local = tetra().positions.astype(np.int64) * 16
        cage = Mesh('cage', local + origin, tetra().triangles)
        triangle = np.array([[0,0,0], [1,0,0], [0,1,0]], dtype=np.int64)
        target = Mesh('target', triangle + origin, np.array([[0,1,2]]))
        # Rounding the unit step here would collapse the translated triangle.
        with self.assertRaisesRegex(ValueError, 'float64'):
            bind_cage(target, cage)

        triangle[1, 0] = 4  # One float64 spacing at this origin.
        target.positions = triangle + origin
        result = deform_with_cage(target, bind_cage(target, cage), local)
        np.testing.assert_array_equal(result.positions, triangle)
        np.testing.assert_array_equal(result.attributes['NORMAL'], np.tile([0,0,1], (3,1)))

    def test_float64_precision_for_controls_and_morph_offsets(self):
        target = mesh([[0,0,0]], [])
        cage = tetra()
        binding = bind_cage(target, cage)
        controls = cage.positions.astype(np.uint64) * 4096
        controls[:, 0] += 2**63
        controls[1, 0] += 1
        with self.subTest('rest cage'), self.assertRaisesRegex(ValueError, 'float64'):
            bind_cage(target, Mesh('cage', controls, cage.triangles))
        with self.subTest('moved cage'), self.assertRaisesRegex(ValueError, 'float64'):
            deform_with_cage(target, binding, controls)
        for step in (-2**54 + 1, np.iinfo(np.int64).max):
            target.morphs['slide'] = {'POSITION': np.array([[step, 0, 0]], dtype=np.int64)}
            with self.subTest(step=step), np.errstate(invalid='raise'):
                with self.assertRaisesRegex(ValueError, 'float64'):
                    deform_with_cage(target, binding, cage.positions)
        for dtype, bad_values, ok_value in (
            (np.int64, (2**63 - 512, np.iinfo(np.int64).max), 2**63 - 1024),
            (np.uint64, (2**64 - 1024, np.iinfo(np.uint64).max), 2**64 - 2048),
        ):
            for step in bad_values:
                target.morphs['slide'] = {'POSITION': np.array([[step, 0, 0]], dtype=dtype)}
                with self.subTest(dtype=dtype, step=step), np.errstate(invalid='raise'):
                    with self.assertRaisesRegex(ValueError, 'float64'):
                        deform_with_cage(target, binding, cage.positions)
            target.morphs['slide'] = {'POSITION': np.array([[ok_value, 0, 0]], dtype=dtype)}
            with self.subTest(dtype=dtype, ok=ok_value), np.errstate(invalid='raise'):
                result = deform_with_cage(target, binding, cage.positions)
                self.assertEqual(result.morphs['slide']['POSITION'][0, 0], float(ok_value))

    def test_float64_precision_rejects_saturating_integer_maxima(self):
        from unittest.mock import patch
        import cage_deform

        class SaturatingArray(np.ndarray):
            def astype(self, dtype, *args, **kwargs):
                dt = np.dtype(dtype)
                if self.dtype.kind == 'f' and dt.kind in 'iu' and dt.itemsize == 8:
                    info = np.iinfo(dt)
                    clipped = np.clip(self, info.min, np.nextafter(2.0**(8*dt.itemsize - (dt.kind == 'i')), 0))
                    out = np.ndarray.astype(clipped, dt, *args, **kwargs)
                    out[self >= 2.0**(8*dt.itemsize - (dt.kind == 'i'))] = info.max
                    return out.view(SaturatingArray)
                return np.ndarray.astype(self, dtype, *args, **kwargs).view(SaturatingArray)

        real_asarray = np.asarray
        def wrapped_asarray(value, *args, **kwargs):
            arr = real_asarray(value, *args, **kwargs)
            return arr.view(SaturatingArray) if arr.dtype.kind in 'iu' else arr

        target = mesh([[0,0,0]], [])
        cage = tetra()
        binding = bind_cage(target, cage)
        with patch.object(cage_deform.np, 'asarray', side_effect=wrapped_asarray):
            for dtype in (np.int64, np.uint64):
                step = np.iinfo(dtype).max
                target.morphs['slide'] = {'POSITION': np.array([[step, 0, 0]], dtype=dtype)}
                with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, 'float64'):
                    deform_with_cage(target, binding, cage.positions)

    def test_float64_precision_before_array_promotion(self):
        cage = tetra()
        target = mesh([[0,0,0]], [])
        binding = bind_cage(target, cage)
        controls = cage.positions.tolist()
        for x in (2**54 + 1, np.int64(2**54 + 1)):
            controls[1][0] = x
            with self.subTest(scalar=type(x)), self.assertRaisesRegex(ValueError, 'float64'):
                deform_with_cage(target, binding, controls)
        if np.finfo(np.longdouble).nmant > np.finfo(np.float64).nmant:
            wide = cage.positions.astype(np.longdouble)
            wide[1, 0] += np.finfo(np.longdouble).eps
            with self.assertRaisesRegex(ValueError, 'float64'):
                deform_with_cage(target, binding, wide)

    def test_large_cage_preserves_small_triangle_and_rest_positions(self):
        for cage in (tetra(), box()):
            if len(cage.positions) == 4:
                cage.positions[:] = [[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]]
            else:
                cage.positions = 2*cage.positions - 1
            cage.positions *= 2**56
            target = mesh([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
            rest = target.positions.copy()
            controls = cage.positions.copy()
            binding = bind_cage(target, cage)
            target.positions[:] = -1
            for shift in ([0,0,0], [16,-32,48]):
                with self.subTest(count=len(controls), shift=shift):
                    cage.positions[:] = controls + shift
                    result = deform_with_cage(target, binding, cage.positions)
                    np.testing.assert_array_equal(result.positions, rest + shift)
                    np.testing.assert_array_equal(result.attributes['NORMAL'],
                                                  np.tile([0,0,1], (3,1)))

            rotation = np.array([[0,0,1], [0,1,0], [-1,0,0]])
            for matrix in (2*np.eye(3), .5*np.eye(3), rotation):
                with self.subTest(count=len(controls), matrix=matrix):
                    result = deform_with_cage(target, binding, controls @ matrix.T)
                    np.testing.assert_array_equal(result.positions, rest @ matrix.T)
                    normal = matrix[:, 2] / np.linalg.norm(matrix[:, 2])
                    np.testing.assert_array_equal(result.attributes['NORMAL'], np.tile(normal, (3,1)))

    def test_large_box_preserves_affine_motion_with_one_extra_change(self):
        cage = box()
        cage.positions = (2*cage.positions - 1) * 2**56
        target = mesh([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
        binding = bind_cage(target, cage)
        moved = 2*cage.positions
        moved[6, 0] += 32
        expected = 2*target.positions
        expected[:, 0] += 32*binding.weights[:, 6]
        np.testing.assert_allclose(deform_with_cage(target, binding, moved).positions,
                                   expected, rtol=0, atol=1e-13)

    def test_large_surface_ignores_unrelated_control(self):
        cage = box()
        h = 2**56
        cage.positions *= h
        # On edge 3-2 and inside face 0-3-2, control 1 has zero influence.
        target = mesh([[1,h,0], [1,h/2,0]], [])
        binding = bind_cage(target, cage)
        moved = cage.positions.copy()
        moved[1, 0] *= 2
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_array_equal(result.positions, target.positions)

    def test_large_surface_morph_follows_local_stretch(self):
        cage = box()
        h = 2**56
        cage.positions *= h
        target = mesh([[h/2,h,0], [h/4,3*h/4,0]], [])
        target.morphs['slide'] = {'POSITION': np.tile([1.,0.,0.], (2,1))}
        binding = bind_cage(target, cage)
        moved = cage.positions.copy()
        moved[3, 0] = -h  # On face 0-3-2, x becomes 2*x - y.
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_array_equal(result.morphs['slide']['POSITION'], [[2,0,0], [2,0,0]])

    def test_large_surface_morph_keeps_small_component_after_cancellation(self):
        cage = box()
        h = 2**56
        cage.positions *= h
        target = mesh([[h/4,h/2,0]], [])
        target.morphs['slide'] = {'POSITION': np.array([[h/8,1,0]])}
        binding = bind_cage(target, cage)
        moved = cage.positions.copy()
        moved[3, 0] = h  # On face 0-3-2, x becomes y.
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_array_equal(result.morphs['slide']['POSITION'], [[1,1,0]])

    def test_large_surface_keeps_motion_below_float_weight_range(self):
        cage = box()
        h, step = 2.**600, 2.**-600
        cage.positions *= h
        target = mesh([[step,h,0]], [])
        target.morphs['slide'] = {'POSITION': np.array([[step,0,0]])}
        binding = bind_cage(target, cage)
        moved = cage.positions.copy()
        moved[2, 0] *= 2
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_array_equal(result.positions, [[2*step,h,0]])
        np.testing.assert_array_equal(result.morphs['slide']['POSITION'], [[2*step,0,0]])

    def test_large_interior_keeps_motion_below_float_weight_range(self):
        cage = box()
        h, step = 2.**600, 2.**-600
        cage.positions *= h
        target = mesh([[h/4,h/2,step]], [])
        target.morphs['slide'] = {'POSITION': np.array([[h/8,0,0]])}
        binding = bind_cage(target, cage)
        np.testing.assert_allclose(binding.weights, [[.5,0,.25,.25,0,0,0,0]], atol=1e-14)
        np.testing.assert_array_equal(deform_with_cage(target, binding, cage.positions).positions,
                                      target.positions)

        # The top weights vanish in float64, but lifting a top control
        # still changes the height. Estimate its slope on a unit box.
        height = 2.**-40
        sample = mesh([[.25,.5,height], [.375,.5,height]], [])
        start, end = bind_cage(sample, box()).weights[:, 7] / height
        moved = cage.positions.copy()
        moved[7, 2] += h
        result = deform_with_cage(target, binding, moved)
        self.assertAlmostEqual(result.positions[0, 2] / step, 1 + start, places=10)
        self.assertAlmostEqual(result.morphs['slide']['POSITION'][0, 2] / step,
                               end - start, places=10)

    def test_box_near_diagonal_recovers_unstable_weights(self):
        cage = box()
        target = mesh([[.3, .3, 1e-320]], [])
        binding = bind_cage(target, cage)
        # Rounding each of the four top weights can cost half a float step.
        np.testing.assert_allclose(binding.weights @ cage.positions, target.positions,
                                   rtol=1e-12, atol=2 * np.finfo(float).smallest_subnormal)

    def test_reconstruction_near_slanted_edge(self):
        cage = box()
        cage.positions -= [.25,0,0]
        cage.positions[:, 1] += .7*cage.positions[:, 0]
        # Both adjacent faces have representable signed volumes, but
        # normalizing the directions to the edge endpoints loses precision.
        target = mesh([[0, 1e-50, 1e-50]], [])
        binding = bind_cage(target, cage)
        np.testing.assert_allclose(binding.weights[0], [.75,.25,0,0,0,0,0,0],
                                   rtol=0, atol=1e-14)

    def test_near_coplanar_exterior_face_keeps_interior_weights(self):
        from decimal import Context, localcontext
        from cage_deform import _precise_weights

        base_p = np.array([
            [1.0, 1.0, 1.0],
            [2.0, 1.5 + 2**-52, 1.5],
            [2.0, 2.0, 1.5 + 2**-50],
            [1.0, 2.0, 1.0],
            [1.0, 1.0, 2.0],
            [2.0, 1.0, 2.0],
            [2.0, 2.0, 2.0],
            [1.0, 2.0, 2.0],
            [1.5, 1.5, 1.5],
        ], dtype=float)
        faces = np.array([
            [0, 8, 1], [1, 8, 2], [2, 8, 3], [3, 8, 0],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ], dtype=int)
        # Case A: tiny exact volume (2**-154) fails both _spherical_weights and prec=40.
        p1 = base_p.copy()
        x1 = np.array([1.25 + 2**-52, 1.25, 1.5 - 2**-51])
        # Case B: non-collinear point fails _precise_weights at prec=40.
        p2 = base_p.copy()
        p2[0] = [1.0, 0.75, 1.0]
        p2[1] = [2.0, 1.5 + 2**-52, 1.5 + 2**-50]
        p2[2] = [2.0 + 2**-52, 2.0, 1.5 + 3 * 2**-50]
        x2 = np.array([1.5 + 2**-51, 1.0, 1.5 - 2**-49])
        # Case C: moderate near-coplanar volume (~5e-12, outside the near=1e-12 list).
        p3 = base_p.copy()
        p3[1] = [2.0, 1.5, 1.5]
        p3[2] = [2.0, 2.0, 1.5]
        x3 = np.array([1.25, 1.1, 1.5 - 2e-11])

        for name, p, x in (('spherical_and_prec40', p1, x1),
                           ('noncollinear_prec40', p2, x2),
                           ('above_near_threshold', p3, x3)):
            with self.subTest(case=name):
                cage = Mesh('cage', p, faces)
                target = mesh([x], [])
                binding = bind_cage(target, cage)
                with localcontext(Context(prec=200)):
                    expected = _precise_weights(x, p, faces).astype(float)
                np.testing.assert_allclose(binding.weights[0], expected, rtol=0, atol=1e-12)
                self.assertTrue(np.all(binding.weights[0] > 0))
                moved = p.copy()
                moved[0, 2] += 1.0
                result = deform_with_cage(target, binding, moved)
                self.assertAlmostEqual(result.positions[0, 2], x[2] + expected[0], places=12)

    def test_extreme_affine_scale_preserves_finite_points_and_morphs(self):
        cage = tetra()
        unit = cage.positions.copy()
        cage.positions *= 2.**600
        target = mesh(cage.positions[:3], [[0,1,2]])
        target.morphs['lift'] = {'POSITION': np.tile(cage.positions[3], (3,1))}
        binding = bind_cage(target, cage)
        moved = unit * 2.**-600
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_array_equal(result.positions, moved[:3])
        np.testing.assert_array_equal(result.morphs['lift']['POSITION'], np.tile(moved[3], (3,1)))

    def test_affine_shift_rounding_preserves_adjacent_controls(self):
        for cage, face in ((tetra(), [0,1,2]), (box(), [0,1,3])):
            with self.subTest(controls=len(cage.positions)):
                cage.positions[:, 0] = 2*cage.positions[:, 0] - 1
                moved = cage.positions.copy()
                moved[:, 0] = np.where(moved[:, 0] < 0, 1.5, np.nextafter(1.5, 2.))
                target = mesh(cage.positions[face], [[0,1,2]])
                result = deform_with_cage(target, bind_cage(target, cage), moved)
                np.testing.assert_array_equal(result.positions, moved[face])
                np.testing.assert_array_equal(result.attributes['NORMAL'], np.tile([0,0,1], (3,1)))

    def test_affine_product_rounding_preserves_an_interior_edge_point(self):
        cage = tetra()
        cage.positions[1, 0] = 2
        right = np.nextafter(1.5, 2.)
        moved = cage.positions.copy()
        moved[:, 0] = 1.5
        moved[1, 0] += 3*(right - 1.5)
        # The exact product is just above half the spacing at 1.5.
        x = np.nextafter(1/3, 1.)
        target = mesh([[0,0,0], [x,0,0], [0,1,0]], [[0,1,2]])
        result = deform_with_cage(target, bind_cage(target, cage), moved)
        np.testing.assert_array_equal(result.positions, [[1.5,0,0], [right,0,0], [1.5,1,0]])
        np.testing.assert_array_equal(result.attributes['NORMAL'], np.tile([0,0,1], (3,1)))

    def test_affine_axis_rounding_preserves_edge_during_nonuniform_cage_edit(self):
        cage = box()
        cage.positions[:, 0] = 2*cage.positions[:, 0] - 1
        right = np.nextafter(1.5, 2.)
        moved = cage.positions.copy()
        moved[:, 0] = np.where(moved[:, 0] < 0, 1.5, right)
        moved[6, 1] += .25
        target = mesh([[-.75,.25,.5], [.75,.25,.5], [-.75,.75,.5]], [[0,1,2]])
        binding = bind_cage(target, cage)
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_array_equal(result.positions[:, 0], [1.5, right, 1.5])
        np.testing.assert_allclose(result.positions[:, 1],
                                   target.positions[:, 1] + .25*binding.weights[:, 6])
        np.testing.assert_array_equal(result.attributes['NORMAL'], np.tile([0,0,1], (3,1)))

    def test_affine_scale_rounding_preserves_control_and_morph_offset(self):
        cage = tetra()
        moved = cage.positions.copy()
        cage.positions[1, 0] = 49
        target = mesh(cage.positions[:3], [[0,1,2]])
        offset = np.tile(cage.positions[1], (3,1))
        target.morphs['slide'] = {'POSITION': offset}
        result = deform_with_cage(target, bind_cage(target, cage), moved)
        with self.subTest('positions'):
            np.testing.assert_array_equal(result.positions, moved[:3])
        with self.subTest('morph offsets'):
            np.testing.assert_array_equal(result.morphs['slide']['POSITION'], np.tile(moved[1], (3,1)))

    def test_single_control_contraction_preserves_tiny_position(self):
        cage = box()
        target = mesh(cage.positions[[0,1,3]], [[0,1,2]])
        binding = bind_cage(target, cage)
        moved = cage.positions.copy()
        moved[1, 0] = 1e-200
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_array_equal(result.positions, moved[[0,1,3]])
        np.testing.assert_array_equal(result.attributes['NORMAL'], np.tile([0,0,1], (3,1)))

    def test_box_near_diagonal_keeps_endpoint_weights(self):
        cage = box()
        for height in (1e-200, 1e-310):
            with self.subTest(height=height):
                target = mesh([[.5, .5, height]], [])
                binding = bind_cage(target, cage)
                np.testing.assert_allclose(binding.weights[0], [.5,0,.5,0,0,0,0,0],
                                           rtol=0, atol=1e-14)
                np.testing.assert_allclose(binding.weights @ cage.positions,
                                           target.positions, rtol=1e-12, atol=0)

    def test_thin_tetra_interior_follows_independent_control(self):
        cage = tetra()
        cage.positions[2] = [1, 5e-13, 0]
        target = mesh([[.25, 5e-14, .25]], [])
        binding = bind_cage(target, cage)
        moved = cage.positions.copy()
        moved[2, 1] += 1
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_allclose(result.positions, target.positions + [0, .1, 0],
                                   rtol=0, atol=1e-14)

    def test_thin_box_interior_keeps_both_sides(self):
        cage = box()
        cage.positions[:, 2] *= 5e-13
        target = mesh([[.25, .4, 5e-14], [.5, .5, 5e-14]], [])
        binding = bind_cage(target, cage)
        np.testing.assert_allclose(binding.weights[:, 4:].sum(axis=1), .1, atol=1e-12, rtol=0)

    def test_short_edge_midpoint_after_control_reordering(self):
        d = 1025 * 2**-53
        for base in (tetra(), box()):
            if len(base.positions) == 4:
                base.positions[:] = [[1,1,0], [0,0,0], [d,0,0], [0,0,1]]
            else:
                base.positions[:] = [[0,1,0], [0,0,0], [d,0,0], [1,1,0],
                                     [0,1,1], [0,0,1], [1,0,1], [1,1,1]]
            target = mesh([[d/2, 0, 0]], [])
            for order in (np.arange(len(base.positions)), np.roll(np.arange(len(base.positions)), 1)):
                with self.subTest(order=order):
                    inverse = np.argsort(order)
                    cage = mesh(base.positions[order], inverse[base.triangles])
                    binding = bind_cage(target, cage)
                    moved = cage.positions.copy()
                    moved[inverse[2], 2] += 1
                    self.assertAlmostEqual(deform_with_cage(target, binding, moved).positions[0, 2],
                                           .5, places=14)

    def test_short_edge_normals_keep_direction_and_area_in_each_cyclic_order(self):
        cage = tetra()
        far = 2**54
        moved = [[far,far,0], [0,0,0], [1,0,0], [0,0,2*far]]
        # The two faces contribute far along Z and twice that along Y.
        shared = np.array([0,2,1]) / np.sqrt(5)
        for face in ([0,1,2], [1,2,0], [2,0,1]):
            with self.subTest(face=face):
                target = mesh(cage.positions, [face, [2,1,3]])
                binding = bind_cage(target, cage)
                normals = deform_with_cage(target, binding, moved).attributes['NORMAL']
                np.testing.assert_allclose(normals, [[0,0,1], shared, shared, [0,1,0]])

    def test_overflowing_edges_keep_direction_and_relative_area(self):
        cage = tetra()
        target = mesh(cage.positions, [[0,1,2], [0,2,3]])
        binding = bind_cage(target, cage)
        moved = [[-1e308,0,0], [1e308,0,0], [-1e308,1,0], [-1e308,0,1e308]]
        with np.errstate(over='raise', invalid='raise'):
            normals = deform_with_cage(target, binding, moved).attributes['NORMAL']
        shared = np.array([1,0,2]) / np.sqrt(5)
        np.testing.assert_allclose(normals, [shared, [0,0,1], shared, [1,0,0]])

    def test_close_controls_and_midpoint_follow_both_ends(self):
        cage = tetra()
        cage.positions[2] = [1, 5e-13, 0]
        points = np.vstack((cage.positions[1], cage.positions[2],
                            (cage.positions[1] + cage.positions[2]) / 2))
        target = mesh(points, [])
        for order in permutations(range(4)):
            with self.subTest(order=order):
                cage.triangles = tetra().triangles[list(order)]
                binding = bind_cage(target, cage)
                np.testing.assert_allclose(binding.weights, [[0,1,0,0], [0,0,1,0],
                                                             [0,.5,.5,0]], atol=1e-12)
                for control in (1, 2):
                    moved = cage.positions.copy()
                    moved[control, 2] += 1
                    expected = points.copy()
                    expected[:, 2] = [control == 1, control == 2, .5]
                    np.testing.assert_allclose(deform_with_cage(target, binding, moved).positions,
                                               expected, atol=1e-15)

    def test_short_edge_near_control_and_nearby_face(self):
        cage = tetra()
        cage.positions[2] = [1, 5e-13, 0]
        cage.triangles = cage.triangles[[1, 0, 2, 3]]
        target = mesh([[1, 5e-14, 0], [.5, 1e-13, 1e-15]], [])
        np.testing.assert_allclose(bind_cage(target, cage).weights,
                                   [[0, .9, .1, 0], [.5, .3, .2, 0]], atol=1e-14)

    def test_cancelling_fan_normals_keep_small_face_in_every_order(self):
        cage = tetra()
        faces = [[0,1,2], [0,2,3], [0,3,4]]
        for e in (2.**-55, 2.**-600):
            # The three crosses sum to (e, e**2, e), even when e**2
            # underflows before normalization or 1 + e rounds to 1.
            points = [[0,0,0], [1,0,0], [0,1,0], [-e,1,0], [1,0,e]]
            expected = np.array([1, e, 1]) / np.sqrt(2)
            for order in permutations(faces):
                with self.subTest(e=e, order=order):
                    target = mesh(points, order)
                    result = deform_with_cage(target, bind_cage(target, cage), cage.positions)
                    np.testing.assert_allclose(result.attributes['NORMAL'][0], expected, rtol=1e-13)

    def test_cancelling_morph_normals_keep_offsets_below_vertex_precision(self):
        cage = tetra()
        e = 2.**-55
        target = mesh([[0,0,0], [1,0,0], [0,1,0], [0,1,0], [1,0,e]],
                      [[0,1,2], [0,2,3], [0,3,4]])
        offsets = np.zeros_like(target.positions)
        offsets[1, 0], offsets[3, 0] = e, -e
        target.morphs['stretch'] = {'POSITION': offsets}
        result = deform_with_cage(target, bind_cage(target, cage), cage.positions)
        active = result.attributes['NORMAL'] + result.morphs['stretch']['NORMAL']
        # The Z sum is (1 + e) + e - 1. Adding offsets to positions in
        # float64 before taking the exact crosses would lose the first e.
        np.testing.assert_allclose(active[0], np.array([1, e, 2]) / np.sqrt(5), rtol=1e-13)

    def test_exactly_cancelling_normals_use_collapsed_fallback(self):
        cage = tetra()
        e = 2.**-55
        target = mesh([[0,0,0], [1,0,0], [0,1,0], [0,e,0], [1,1,0], [1,e,0]],
                      [[0,1,2], [0,1,3], [0,4,1], [0,5,1]])
        result = deform_with_cage(target, bind_cage(target, cage), cage.positions)
        np.testing.assert_array_equal(result.attributes['NORMAL'][:2], [[0,1,0], [0,1,0]])

    def test_mixed_scale_normals_preserve_area_weighting(self):
        cage = tetra()
        target = mesh(cage.positions, [[0,1,2], [0,3,1]])
        binding = bind_cage(target, cage)
        for scale in (1e-7, 1e-100, 1e-200):
            with self.subTest(scale=scale):
                moved = cage.positions * [scale, scale, 1]
                normals = deform_with_cage(target, binding, moved).attributes['NORMAL']
                shared = np.array([0, 1, scale]) / np.hypot(1, scale)
                np.testing.assert_allclose(normals, [shared, shared, [0,0,1], [0,1,0]])

    def test_normals_keep_direction_at_small_scales_and_collapse(self):
        cage = tetra()
        target = mesh(cage.positions[:3], [[0,1,2]])
        binding = bind_cage(target, cage)
        for scale in (1, 1e-7, 1e-100):
            result = deform_with_cage(target, binding, cage.positions * scale)
            np.testing.assert_allclose(result.attributes['NORMAL'],
                                       np.tile([0,0,1], (3,1)), atol=1e-12)
        result = deform_with_cage(target, binding, np.zeros_like(cage.positions))
        np.testing.assert_allclose(result.attributes['NORMAL'], np.tile([0,1,0], (3,1)))

    def test_active_morph_follows_nonuniform_box_deformation(self):
        cage = box()
        target = mesh([[0,0,0], [1,0,0], [1,1,0]], [[0,1,2]])
        target.morphs['lift'] = {'POSITION': np.tile([0., 0., .5], (3, 1))}
        target.morph_defaults['lift'] = 1
        binding = bind_cage(target, cage)
        moved = cage.positions.copy()
        moved[6, 2] = 3
        cage.triangles[:] = 0  # Evaluation must use the bound cage topology.
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_allclose(active_shape(result), [[0,0,.5], [1,0,.5], [1,1,1.5]])
        normals = result.attributes['NORMAL'] + result.morphs['lift']['NORMAL']
        np.testing.assert_allclose(normals, np.tile([0,-1,1], (3,1)) / np.sqrt(2))

    def test_distant_morph_follows_translation_and_scaling(self):
        cage = tetra()
        shift = np.array([2.**54, 0, 0])
        local = 16*cage.positions
        cage.positions = local + shift
        points = np.array([[4,2,2], [8,2,2], [4,4,2]])
        target = mesh(points + shift, [[0,1,2]])
        offsets = np.tile([1.,0.,0.], (3,1))
        target.morphs['slide'] = {'POSITION': offsets}
        target.morph_defaults['slide'] = 1
        binding = bind_cage(target, cage)
        for scale in (1, 2):
            with self.subTest(scale=scale):
                result = deform_with_cage(target, binding, scale*local)
                np.testing.assert_array_equal(active_shape(result), scale*(points + offsets))
                np.testing.assert_array_equal(result.morphs['slide']['POSITION'], scale*offsets)

    def test_distant_morph_follows_local_box_stretch(self):
        cage = box()
        shift = np.array([2.**54, 0, 0])
        local = 16*cage.positions
        cage.positions = local + shift
        target = mesh(cage.positions[[0,3,4]], [[0,1,2]])
        target.morphs['slide'] = {'POSITION': np.tile([1.,0.,0.], (3,1))}
        target.morph_defaults['slide'] = 1
        moved = local.copy()
        moved[1, 0] = 32
        binding = bind_cage(target, cage)
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_allclose(active_shape(result), [[2,0,0], [1,16,0], [1,0,16]])
        # The output origin must not erase a deformed offset either.
        distant = deform_with_cage(target, binding, moved + shift)
        np.testing.assert_allclose(distant.morphs['slide']['POSITION'],
                                   [[2,0,0], [1,0,0], [1,0,0]])
        normals = distant.attributes['NORMAL'] + distant.morphs['slide']['NORMAL']
        np.testing.assert_allclose(normals, np.tile([16,1,1], (3,1)) / np.sqrt(258))

    def test_interior_morph_is_independent_of_control_numbering(self):
        unit = box()
        unit.positions = 2*unit.positions - 1
        lift = center_slopes()[1]
        target = mesh([[0,0,0]], [])
        for h, step in ((2.**56, 1.), (2.**600, 2.**-600)):
            target.morphs['slide'] = {'POSITION': np.array([[step,0,0]])}
            for order in (np.arange(8), np.array([0,3,2,1,4,5,6,7])):
                with self.subTest(h=h, order=order):
                    inverse = np.argsort(order)
                    cage = mesh(h*unit.positions[order], inverse[unit.triangles])
                    moved = cage.positions.copy()
                    moved[inverse[1], 2] += h
                    result = deform_with_cage(target, bind_cage(target, cage), moved)
                    np.testing.assert_allclose(result.morphs['slide']['POSITION'] / step,
                                               [[1,0,lift]], atol=1e-11, rtol=0)

    def test_interior_weights_keep_small_difference_between_opposite_controls(self):
        cage = box()
        h = 2.**56
        cage.positions = h*(2*cage.positions - 1)
        target = mesh([[0,0,0], [1,0,0]], [])
        moved = cage.positions.copy()
        # The two corners have equal center weights but different X slopes.
        moved[[1,7], 2] += [h,-h]
        result = deform_with_cage(target, bind_cage(target, cage), moved)
        slopes = center_slopes()
        np.testing.assert_allclose(result.positions[:, 2], [0, slopes[1] - slopes[7]],
                                   atol=1e-11, rtol=0)

    def test_shifted_nonuniform_cage_preserves_cancelling_residual_and_normal(self):
        cage = box()
        h = 2.**56
        cage.positions = h * (2 * cage.positions - 1)
        target = mesh([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
        binding = bind_cage(target, cage)
        # Full cancellation in residual_motion masked by a 2**42 shift.
        moved = cage.positions.copy()
        moved[:, 2] += 2.**42
        moved[5, 2] += h
        moved[3, 2] -= h
        result = deform_with_cage(target, binding, moved)
        np.testing.assert_allclose(result.positions[:, 2] - 2.**42, [0, .25, -.25],
                                   rtol=0, atol=1e-12)
        expected_normal = np.array([-.25, .25, 1.0]) / np.sqrt(1.125)
        np.testing.assert_allclose(result.attributes['NORMAL'],
                                   np.tile(expected_normal, (3, 1)), rtol=0, atol=1e-12)
        # Partial cancellation where |residual_motion| >= 1e-5 * residual_bound
        # still leaves float64 weight rounding large relative to |result|.
        moved_partial = cage.positions.copy()
        moved_partial[:, 2] += 2.**42
        moved_partial[5, 2] += h
        moved_partial[3, 2] -= (1 - 2.**-10) * h
        result_partial = deform_with_cage(target, binding, moved_partial)
        base_z = result_partial.positions[0, 2]
        np.testing.assert_allclose(result_partial.positions[:, 2] - base_z,
                                   [0, .25 - 2.**-10 / 6, -.25 + 2.**-10 / 12],
                                   rtol=0, atol=2**-8)
        np.testing.assert_allclose(result_partial.attributes['NORMAL'],
                                   np.tile(expected_normal, (3, 1)), rtol=0, atol=1e-2)

    def test_sheared_nonuniform_cage_morph_preserves_cancelling_residual(self):
        unit = box()
        unit.positions = 2 * unit.positions - 1
        h = 2.**56
        cage = mesh(h * unit.positions, unit.triangles)
        target = mesh([[-h/4, 1, 0]], [])
        offset = np.array([[h/2, 0, 0]])
        target.morphs['slide'] = {'POSITION': offset}
        binding = bind_cage(target, cage)
        moved = cage.positions.copy()
        moved[:, 2] += 2.**-11 * moved[:, 0]
        moved[[5, 7], 2] += h
        result = deform_with_cage(target, binding, moved)
        step = 2**-16
        samples = mesh([[-.25, step, 0], [.25, step, 0]], [])
        start_w, end_w = bind_cage(samples, unit).weights[:, [5, 7]].sum(axis=1)
        expected_residual = (end_w - start_w) / step
        shear = 2.**-11 * (h / 2)
        self.assertAlmostEqual(result.morphs['slide']['POSITION'][0, 2] - shear,
                               float(np.float64(shear + expected_residual) - shear), places=2)
        self.assertLess(abs((result.morphs['slide']['POSITION'][0, 2] - shear) - expected_residual),
                        2**-7)

    def test_interior_morph_keeps_small_change_during_large_slide(self):
        unit = box()
        unit.positions = 2*unit.positions - 1
        h = 2.**56
        cage = mesh(h*unit.positions, unit.triangles)
        target = mesh([[-h/4,1,0]], [])
        target.morphs['slide'] = {'POSITION': np.array([[h/2,0,0]])}
        moved = cage.positions.copy()
        moved[[1,3], 2] += h
        result = deform_with_cage(target, bind_cage(target, cage), moved)
        # A half turn about Z swaps the lifted controls and maps the start
        # to (h/4,-1,0). Only a two-unit Y difference remains.
        step = 2**-16
        samples = mesh([[.25,-step,0], [.25,step,0]], [])
        lo, hi = bind_cage(samples, unit).weights[:, [1,3]].sum(axis=1)
        self.assertAlmostEqual(result.morphs['slide']['POSITION'][0, 2],
                               (hi-lo)/step, places=8)

    def test_morph_from_surface_to_interior_keeps_small_weight_change(self):
        cage = box()
        h = 2.**56
        cage.positions *= h
        target = mesh([[h/4,h/2,0]], [])
        target.morphs['up'] = {'POSITION': np.array([[0.,0.,1.]])}
        moved = cage.positions.copy()
        moved[3, 0] -= h
        result = deform_with_cage(target, bind_cage(target, cage), moved)
        # One-sided second-order reference at the unit scale.
        step = 2**-14
        samples = mesh([[.25,.5,z] for z in (0, step, 2*step)], [])
        a, b, c = bind_cage(samples, box()).weights[:, 3]
        dx = (3*a - 4*b + c)/(2*step)
        np.testing.assert_allclose(result.morphs['up']['POSITION'], [[dx,0,1]], atol=1e-7)

    def test_shared_morph_dictionary_is_deformed_once(self):
        cage = tetra()
        target = mesh([[.1,.1,.1], [.3,.1,.1], [.1,.3,.1]], [[0,1,2]])
        offsets = np.tile([0.,0.,.1], (3,1))
        target.morphs['first'] = target.morphs['second'] = {'POSITION': offsets.copy()}
        result = deform_with_cage(target, bind_cage(target, cage), 2*cage.positions)
        for name in target.morphs:
            with self.subTest(name=name):
                np.testing.assert_array_equal(target.morphs[name]['POSITION'], offsets)
                np.testing.assert_array_equal(result.morphs[name]['POSITION'], 2*offsets)
                result.morph_defaults = {name: 1}
                np.testing.assert_allclose(active_shape(result), 2*(target.positions + offsets))

    def test_invalid_morph_positions_are_rejected(self):
        cage = tetra()
        target = mesh([[0,0,0], [1,0,0], [0,1,0]], [[0,1,2]])
        binding = bind_cage(target, cage)
        target.morphs['shape'] = {'NORMAL': np.zeros((3, 3))}
        with self.assertRaisesRegex(ValueError, 'position deltas'):
            deform_with_cage(target, binding, cage.positions)
        for offsets in (np.zeros((1, 3)), np.full((3, 3), np.nan)):
            target.morphs['shape'] = {'POSITION': offsets}
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                deform_with_cage(target, binding, cage.positions)

    def test_morph_normals_keep_short_edges_after_large_slide(self):
        cage = tetra()
        far = 2.**100
        cage.positions *= far
        target = mesh([[1,0,0], [far,0,0], [1,1,0]], [[0,1,2]])
        # Sliding the second vertex to X=0 leaves an edge with X=-1.
        for name, z in (('flat', 0), ('raised', 1)):
            target.morphs[name] = {'POSITION': np.array([[0,0,0], [-far,0,z], [0,0,0]])}
        result = deform_with_cage(target, bind_cage(target, cage), cage.positions)
        for name, normal in (('flat', [0,0,-1]), ('raised', [-1,0,-1])):
            active = result.attributes['NORMAL'] + result.morphs[name]['NORMAL']
            np.testing.assert_allclose(active, np.tile(normal, (3,1)) / np.linalg.norm(normal))

    def test_active_morph_normals_survive_gltf_export(self):
        from rig_facial import create_morph_target
        from rig_gltf import export_geometry, read_gltf
        cage = tetra()
        target = mesh([[.1,.1,.1], [.3,.1,.1], [.1,.3,.1]], [[0,1,2]])
        target.attributes['NORMAL'] = np.tile([0.,0.,1.], (3,1))
        delta = np.zeros((3, 3)); delta[2, 2] = .2
        target = create_morph_target(target, 'shape', deltas=delta)
        target.morph_defaults['shape'] = 1
        original = deepcopy(target)
        binding = bind_cage(target, cage)
        rotation = np.array([[0,0,1], [0,1,0], [-1,0,0]])
        for matrix in (np.eye(3), rotation):
            with self.subTest(matrix=matrix), TemporaryDirectory() as directory:
                result = deform_with_cage(target, binding, cage.positions @ matrix.T)
                expected = (target.positions + delta) @ matrix.T
                np.testing.assert_allclose(active_shape(result), expected)
                path = Path(directory) / 'shape.gltf'
                export_geometry(Geometry([result], materials=[{}]), path)
                doc = read_gltf(path)
                exported = doc.json['meshes'][0]
                self.assertEqual(exported['weights'], [1])
                primitive = exported['primitives'][0]
                base, shape = primitive['attributes'], primitive['targets'][0]
                points = doc.accessor(base['POSITION']) + doc.accessor(shape['POSITION'])
                np.testing.assert_allclose(points, expected, atol=1e-7)
                normals = doc.accessor(base['NORMAL'])
                np.testing.assert_allclose(normals, target.attributes['NORMAL'] @ matrix.T)
                active = normals + doc.accessor(shape['NORMAL'])
                normal = np.cross(points[1] - points[0], points[2] - points[0])
                np.testing.assert_allclose(active, np.tile(normal / np.linalg.norm(normal), (3,1)),
                                           atol=1e-7)
        np.testing.assert_array_equal(target.morphs['shape']['POSITION'], delta)
        np.testing.assert_array_equal(target.morphs['shape']['NORMAL'], original.morphs['shape']['NORMAL'])
        np.testing.assert_array_equal(target.attributes['NORMAL'], original.attributes['NORMAL'])

    def test_thin_face_barycentric_reconstruction(self):
        cage = tetra()
        cage.positions[2] = [1, 1e-9, 0]
        point = np.array([[.5, 2.5e-10, 0]])
        target = mesh(point, [])
        binding = bind_cage(target, cage)
        np.testing.assert_allclose(binding.weights[0], [.5, .25, .25, 0], atol=1e-12)
        np.testing.assert_allclose(deform_with_cage(target, binding, cage.positions).positions,
                                   point, atol=1e-15)

    def test_near_edge_identity_and_affine(self):
        cage = tetra()
        points = np.array([[.5, a, b] for a, b in ((1e-10, 1e-10),
                            (1e-9, 2e-10), (1e-7, 3e-8))])
        target = mesh(points, [])
        binding = bind_cage(target, cage)
        expected = np.column_stack((1-points.sum(axis=1), points))
        np.testing.assert_allclose(binding.weights, expected, atol=1e-10)
        matrix = np.array([[0, -2, .5], [1.5, 0, .2], [0, 0, .7]])
        moved = cage.positions @ matrix.T + [3, -2, 1]
        np.testing.assert_allclose(deform_with_cage(target, binding, cage.positions).positions,
                                   points, atol=1e-10)
        np.testing.assert_allclose(deform_with_cage(target, binding, moved).positions,
                                   points @ matrix.T + [3, -2, 1], atol=1e-10)

    def test_deformation_invalidates_tangents_and_morph_tangents(self):
        cage = tetra()
        target = mesh([[.1,.1,.1], [.3,.1,.1], [.1,.3,.1]], [[0,1,2]])
        target.attributes['NORMAL'] = np.tile([0., 0., 1.], (3, 1))
        target.attributes['TANGENT'] = np.tile([1., 0., 0., 1.], (3, 1))
        target.attributes['TEXCOORD_0'] = np.array([[0.,0.], [1.,0.], [0.,1.]])
        target.morphs['shape'] = {'POSITION': np.zeros((3, 3)), 'TANGENT': np.ones((3, 3))}
        matrix = np.array([[0,0,1], [0,1,0], [-1,0,0]])
        result = deform_with_cage(target, bind_cage(target, cage), cage.positions @ matrix.T)
        np.testing.assert_allclose(result.attributes['NORMAL'], np.tile([1,0,0], (3,1)), atol=1e-12)
        self.assertNotIn('TANGENT', result.attributes)
        self.assertNotIn('TANGENT', result.morphs['shape'])
        self.assertIn('POSITION', result.morphs['shape'])
        self.assertIn('TEXCOORD_0', result.attributes)
        self.assertIn('TANGENT', target.attributes)
        self.assertIn('TANGENT', target.morphs['shape'])

    def test_identity_affine_and_surface(self):
        for cage in (tetra(), box()):
            points = np.vstack((cage.positions, cage.positions[cage.triangles[0]].mean(axis=0),
                                (cage.positions[0]+cage.positions[1])/2,
                                [[.1,.2,.15],[.2,.1,.3]]))
            target = mesh(points, [[0,1,2]])
            weights = bind_cage(target, cage)
            np.testing.assert_allclose(weights.weights.sum(axis=1), 1, atol=1e-12)
            result = deform_with_cage(target, weights, cage.positions)
            np.testing.assert_allclose(result.positions, points, atol=1e-6)
            matrix = np.array([[0,-2,0],[1.5,0,.2],[0,0,.7]])
            moved = cage.positions @ matrix.T + [3,-2,1]
            result = deform_with_cage(target, weights, moved)
            np.testing.assert_allclose(result.positions, points @ matrix.T + [3,-2,1], atol=1e-5)
            self.assertIn('NORMAL', result.attributes)
            np.testing.assert_array_equal(target.positions, points)

    def test_invalid_cages_and_inputs(self):
        cage = tetra(); target = mesh([[.2,.2,.2]], [])
        for bad in (cage.triangles[:-1], cage.triangles * 0,
                    np.vstack((cage.triangles[:1, ::-1], cage.triangles[1:]))):
            broken = deepcopy(cage); broken.triangles = bad
            with self.assertRaises(ValueError): bind_cage(target, broken)
        broken = deepcopy(cage); broken.positions[:,2] = 0
        with self.assertRaises(ValueError): bind_cage(target, broken)
        broken = deepcopy(cage); broken.positions[0,0] = np.nan
        with self.assertRaises(ValueError): bind_cage(target, broken)
        weights = bind_cage(target, cage)
        with self.assertRaises(ValueError): deform_with_cage(target, weights, cage.positions[:-1])
        bad = deepcopy(target); bad.positions[0,0] = np.inf
        with self.assertRaises(ValueError): bind_cage(bad, cage)
        bad = deepcopy(target); bad.triangles = np.array([[0,0,0]])
        with self.assertRaises(ValueError): deform_with_cage(bad, weights, cage.positions)

    def test_dense_prop_bends_without_flipped_triangles(self):
        # Subdivide each face of a box into a 2 by 2 lattice: 26 vertices.
        base = box()
        vertices = [tuple(p) for p in base.positions]
        lookup = {p: i for i, p in enumerate(vertices)}
        faces = []
        def index(p):
            p = tuple(p)
            if p not in lookup:
                lookup[p] = len(vertices); vertices.append(p)
            return lookup[p]
        for quad in ([0,3,2,1], [4,5,6,7], [0,1,5,4],
                     [1,2,6,5], [2,3,7,6], [3,0,4,7]):
            a,b,c,d = base.positions[quad]
            grid = [[index((1-u)*(1-v)*a+u*(1-v)*b+u*v*c+(1-u)*v*d)
                     for u in (0,.5,1)] for v in (0,.5,1)]
            for y in range(2):
                for x in range(2):
                    i,j,k,l = grid[y][x],grid[y][x+1],grid[y+1][x+1],grid[y+1][x]
                    faces.extend([[i,j,k],[i,k,l]])
        cage = mesh(vertices, faces)
        self.assertEqual(len(vertices), 26)
        x,y = np.meshgrid(np.linspace(.1,.9,100), np.linspace(.1,.9,100))
        points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size,.5)))
        faces = []
        for row in range(99):
            for col in range(99):
                i = row*100+col
                faces.extend([[i,i+1,i+101],[i,i+101,i+100]])
        target = mesh(points, faces)
        binding = bind_cage(target, cage)
        moved = cage.positions.copy()
        moved[:, 2] += .25*(moved[:, 0]-.5)**2
        result = deform_with_cage(target, binding, moved)
        tri = result.positions[target.triangles]
        normals = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
        self.assertTrue(np.all(normals[:,2] > 0))
        self.assertGreater(np.ptp(result.positions[:,2]), .01)

    def test_storage_limit(self):
        from unittest.mock import patch
        with patch('cage_deform.MAX_WEIGHT_BYTES', 1):
            with self.assertRaises(ValueError): bind_cage(mesh([[.2,.2,.2]], []), tetra())

if __name__ == '__main__': unittest.main()
