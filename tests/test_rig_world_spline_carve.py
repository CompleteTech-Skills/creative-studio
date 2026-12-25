"""Carved terrain and ribbon agreement, smooth banks, refusals and Scene3D reuse."""
from collections import Counter
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from rig_errors import RigError
from scene3d_environment import plan
from scene3d_terrain import Heightfield
from world_spline_carve import carve

CURVED = [[-9, -6], [-3, -2], [2, 4], [9, 5]]


def flat(width=20, depth=20, resolution=81, height=0., elevation=5, **options):
    return Heightfield(width=width, depth=depth, resolution=resolution, elevation=elevation,
                       heights=np.full((resolution, resolution), height), **options)


def faces(mesh):
    """Triangle corners as an array of shape (triangle, corner, xyz)."""
    return np.array(mesh.vertices)[np.array(mesh.triangles)]


def upward_areas(mesh):
    a, b, c = np.moveaxis(faces(mesh), 1, 0)
    return np.cross(b-a, c-a)[:, 1]/2


def ground(terrain, points):
    return np.array([terrain.sample(min(max(x, -terrain.width/2), terrain.width/2),
                                    min(max(z, -terrain.depth/2), terrain.depth/2))['height']
                     for x, _, z in points.tolist()])


def surface_height(mesh, x, z):
    """Height of the mesh above (x, z), found without the carver's own bookkeeping."""
    a, b, c = np.moveaxis(faces(mesh), 1, 0)
    def side(p, q):
        return (q[:, 2]-p[:, 2])*(x-p[:, 0])-(q[:, 0]-p[:, 0])*(z-p[:, 2])
    weights = np.column_stack([side(b, c), side(c, a), side(a, b)])
    weights /= weights.sum(axis=1, keepdims=True)
    best = weights.min(axis=1).argmax()
    return float(weights[best]@np.array([a[best, 1], b[best, 1], c[best, 1]])), float(weights[best].min())


def outline(mesh):
    """Edges used by one triangle only, after checking that no edge is used twice one way."""
    edges = Counter((t[i], t[(i+1) % 3]) for t in mesh.triangles for i in range(3))
    assert max(edges.values()) == 1, 'Triangles overlap or disagree in direction.'
    return {a: b for a, b in edges if (b, a) not in edges}


CASES = {
    'undulating': (dict(seed=3), CURVED, 1, 2),
    'coarse oblong': (dict(seed=5, width=60, depth=30, resolution=33, elevation=4), [[-28, -9], [0, 2], [27, 5]], 2.5, 3),
    'cut off by the terrain edge': (dict(seed=3), [[-10, -6], [-3, -2], [2, 4], [10, 5]], 1, 2),
    'along grid lines': (dict(seed=4), [[-10, 0], [10, 0]], 1.25, 1.25),
    'along the terrain edge': (dict(seed=4, width=17.3), [[-8.65, -9], [-8.65, -2.3], [-8.65, 9]], 1, 2),
    'along cell diagonals': (dict(seed=4), [[-7.5, 7.5], [7.5, -7.5]], 1.25, 2),
    'between grid points': (dict(seed=3, resolution=65), [[-5.9375, -1.875], [5.625, 5.625]], 1.4, 1),
}


class RibbonTests(unittest.TestCase):
    def test_centerline_ground_matches_the_ribbon_within_a_millimeter(self):
        for name, (terrain, points, half_width, falloff) in CASES.items():
            with self.subTest(name):
                result = carve(Heightfield(**terrain), points, half_width, falloff)
                for x, _, z in result.centerline[2:-2:5]:
                    height, inside = surface_height(result.ribbon, x, z)
                    self.assertGreater(inside, -1e-4)
                    gap = height-result.terrain.sample(x, z)['height']
                    self.assertGreater(gap, 0)
                    self.assertLessEqual(gap, .001)

    def test_ribbon_keeps_one_clearance_everywhere_so_it_cannot_float_or_clip(self):
        rng = np.random.default_rng(1)
        for name, (terrain, points, half_width, falloff) in CASES.items():
            for lift in (.0005, .001) if name == 'undulating' else (.0005,):
                with self.subTest(name, lift=lift):
                    result = carve(Heightfield(**terrain), points, half_width, falloff, lift=lift)
                    corners = faces(result.ribbon)
                    inside = np.einsum('ij,ijk->ik', rng.dirichlet([1, 1, 1], len(corners)), corners)
                    for sample in (np.array(result.ribbon.vertices), inside):
                        np.testing.assert_allclose(sample[:, 1]-ground(result.terrain, sample), lift, rtol=0, atol=1e-9)

    def test_ribbon_is_one_upward_sheet_without_holes(self):
        for name, (terrain, points, half_width, falloff) in CASES.items():
            with self.subTest(name):
                result = carve(Heightfield(**terrain), points, half_width, falloff)
                self.assertGreater(upward_areas(result.ribbon).min(), 0)
                self.assertGreater(upward_areas(result.terrain.mesh()).min(), 0)
                border = outline(result.ribbon)
                start = at = next(iter(border))
                for steps in range(1, len(border)+1):
                    at = border[at]
                    if at == start:
                        break
                self.assertEqual(steps, len(border), 'The ribbon has more than one outline.')
                strip = 2*half_width*result.length_m
                if name == 'along the terrain edge':
                    strip /= 2
                area = upward_areas(result.ribbon).sum()
                self.assertLessEqual(area, strip*(1+1e-9))
                self.assertGreater(area, strip*(.99 if name.startswith('cut off') else .999))

    def test_texture_runs_left_to_right_and_forward_at_one_scale(self):
        for points in ([[-6, 0], [6, 0]], [[6, 0], [-6, 0]], [[0, -6], [0, 6]], [[-4, -4], [4, 5]]):
            with self.subTest(points=points):
                result = carve(flat(), points, 1.5, 1)
                a, b = np.array(points, float)
                forward = (b-a)/np.linalg.norm(b-a)
                # Seen from above with +X to the right, +Z points down the page.
                right = np.array([-forward[1], forward[0]])
                offset = np.array(result.ribbon.vertices)[:, [0, 2]]-a
                expected = np.column_stack([offset@right/3+.5, offset@forward/3])
                np.testing.assert_allclose(result.ribbon.texcoords, expected, rtol=0, atol=1e-9)
        curved = carve(Heightfield(seed=3), CURVED, 1, 2)
        texcoords = np.array(curved.ribbon.texcoords)
        np.testing.assert_allclose([texcoords.min(axis=0), texcoords.max(axis=0)], [[0, 0], [1, curved.length_m/2]], rtol=1e-3, atol=1e-9)


class BankTests(unittest.TestCase):
    def test_level_bed_and_smooth_bank_have_the_documented_cross_section(self):
        terrain = flat(resolution=161, height=2.)
        result = carve(terrain, [[-10, 0], [10, 0]], 1.5, 3, elevations=[1, 1])
        for z in np.linspace(-10, 10, 161):
            t = min(max((abs(z)-1.5)/3, 0), 1)
            for x in (-10, -2.5, 0, 10):
                self.assertAlmostEqual(result.terrain.sample(float(x), float(z))['height'], 1+t*t*(3-2*t), delta=1e-12)
        self.assertLess(result.profile_error_m, 1e-12)
        self.assertAlmostEqual(result.length_m, 20)

    def test_slope_steps_vanish_with_the_grid_along_bends_grades_and_ends(self):
        # A crease keeps its slope step however fine the grid; a C1 surface halves it.
        paths = {'bend': ([[-8, -4], [-3, 0], [3, 1], [8, 4]], [0, .8, 1.2, 2.5]),
                 'grade ending inside the terrain': ([[-5, 1], [5, -2]], [-1, 1.5])}
        for name, (points, elevations) in paths.items():
            steps = []
            for n in (129, 257):
                axis = np.linspace(-10, 10, n)
                hill = Heightfield(resolution=n, elevation=9, heights=3+.2*axis[None]-.1*axis[:, None])
                heights = carve(hill, points, 1.2, 1.8, elevations=elevations).terrain.heights
                steps.append(max(np.abs(np.diff(heights, 2, axis=k)).max() for k in (0, 1))/(20/(n-1)))
            with self.subTest(name):
                self.assertLess(steps[1], .6*steps[0])

    def test_ground_outside_the_corridor_and_the_given_terrain_stay_untouched(self):
        terrain = Heightfield(seed=3, resolution=65)
        before = terrain.heights.copy()
        result = carve(terrain, CURVED, 1, 2)
        np.testing.assert_array_equal(terrain.heights, before)
        axis = np.linspace(-10, 10, 65)
        x, z = np.meshgrid(axis, axis)
        line = np.array(result.centerline)
        distance = np.sqrt(((x[..., None]-line[:, 0])**2+(z[..., None]-line[:, 2])**2).min(axis=-1))
        np.testing.assert_array_equal(result.terrain.heights[distance > 3.01], before[distance > 3.01])
        self.assertTrue((result.terrain.heights[distance < 1.5] != before[distance < 1.5]).all())
        self.assertGreater(result.terrain.sample(-10., -10.)['height'], -2)
        self.assertEqual((result.terrain.width, result.terrain.elevation_limit), (20, 2))


class CenterlineTests(unittest.TestCase):
    def test_path_meets_every_point_and_elevation(self):
        elevations = [1, -.5, .25, 2]
        line = np.array(carve(flat(), CURVED, 1, 2, elevations=elevations).centerline)
        for (x, z), y in zip(CURVED, elevations):
            self.assertLess(np.abs(line-[x, y, z]).max(axis=1).min(), 1e-12)
        turns = np.diff(line[:, [0, 2]], axis=0)
        angles = np.abs(np.diff(np.unwrap(np.arctan2(turns[:, 1], turns[:, 0]))))
        self.assertLess(angles.max(), math.radians(5))

    def test_ground_height_is_the_default_elevation(self):
        terrain = Heightfield(seed=3)
        heights = [terrain.sample(*point)['height'] for point in CURVED]
        default, explicit = carve(terrain, CURVED, 1, 2), carve(terrain, CURVED, 1, 2, elevations=heights)
        self.assertEqual(default.centerline, explicit.centerline)
        self.assertEqual(default.ribbon, explicit.ribbon)

    def test_uneven_point_spacing_makes_no_loop(self):
        # Uniform Catmull-Rom doubles back in the short span.
        line = np.array(carve(flat(), [[-9, 0], [0, 0], [.5, .05], [9, 1]], .8, .8).centerline)
        self.assertTrue((np.diff(line[:, 0]) > 0).all())

    def test_profile_error_reports_a_grid_too_coarse_for_the_grade(self):
        bumpy = dict(points=[[-8, 0], [-3, 0], [3, 0], [8, 0]], half_width=2, falloff=2, elevations=[0, 2, -2, 0])
        coarse = carve(flat(resolution=17), **bumpy)
        fine = carve(flat(resolution=129), **bumpy)
        self.assertGreater(coarse.profile_error_m, .05)
        self.assertLess(fine.profile_error_m, .005)


class RefusalTests(unittest.TestCase):
    def test_unusable_requests_are_refused_and_change_nothing(self):
        terrain = flat(resolution=41)
        steep = flat(resolution=41, max_slope=10)
        straight = [[-5, 0], [5, 0]]
        layout, geometry, edit = 'SCENE3D_LAYOUT', 'SCENE3D_GEOMETRY', 'SCENE3D_EDIT'
        cases = {
            'not a terrain': (edit, 'Heightfield', dict(terrain=[[0, 0], [0, 0]])),
            'one point': (edit, '2 to 256', dict(points=[[0, 0]])),
            'too many points': (edit, '2 to 256', dict(points=[[x/50, 0] for x in range(257)])),
            'three coordinates': (edit, '2 to 256', dict(points=[[0, 0, 0], [1, 0, 0]])),
            'not a number': (geometry, 'finite', dict(points=[[0, 0], [math.nan, 0]])),
            'repeated point': (edit, 'empty spans', dict(points=[[0, 0], [0, 0], [5, 0]])),
            'point outside': (edit, 'exceeds terrain', dict(points=[[0, 0], [10.1, 0]])),
            'curve outside': (layout, 'outside the terrain', dict(points=[[-6, 4], [-3, 10], [3, 10], [6, 4]])),
            'zero width': (geometry, 'half width', dict(half_width=0)),
            'negative falloff': (geometry, 'falloff', dict(falloff=-1)),
            'narrower than a cell': (layout, 'cell diagonal', dict(half_width=.7)),
            'bank within a cell': (layout, 'cell diagonal', dict(falloff=.7)),
            'missing elevation': (edit, 'one elevation per point', dict(elevations=[1])),
            'infinite elevation': (geometry, 'finite', dict(elevations=[0, math.inf])),
            'above the elevation bound': (edit, 'Path exceeds the terrain elevation bound', dict(elevations=[0, 5.1])),
            'grade over the bound past its end': (edit, 'Carved terrain exceeds', dict(elevations=[3, 5])),
            'steeper than the slope limit': (edit, 'slope limit', dict(terrain=steep, elevations=[-1, -1])),
            'no lift': (geometry, 'lift', dict(lift=0)),
            'lift over a millimeter': (edit, 'Lift', dict(lift=.0011)),
            'sharp bend': (layout, 'too close to itself', dict(points=[[-5, 0], [0, 0], [-4.5, 1.5]])),
            'crossing': (layout, 'too close to itself', dict(points=[[-8, 0], [4, 0], [8, 4], [4, 8], [0, 4], [0, -8]])),
            'parallel stretches': (layout, 'too close to itself',
                                   dict(points=[[-8, -1.2], [2, -1.2], [6, -3], [9, 0], [6, 3], [2, 1.2], [-8, 1.2]])),
            'ring with a narrow gap': (layout, 'too close to itself', dict(points=[
                [6*math.cos(a), 6*math.sin(a)] for a in np.linspace(.12, 2*math.pi-.12, 24)])),
            'straight back': (layout, 'itself', dict(points=[[-5, 0], [5, 0], [-5, 0]])),
            'too long': (layout, 'shorter parts', dict(points=[[-9.9+19.8*(i % 2), i/20] for i in range(120)])),
        }
        for name, (code, message, changes) in cases.items():
            with self.subTest(name):
                request = dict(terrain=terrain, points=straight, half_width=1, falloff=1) | changes
                with self.assertRaisesRegex(RigError, message) as caught:
                    carve(**request)
                self.assertEqual(caught.exception.report['code'], code)
        self.assertFalse(terrain.heights.any() or steep.heights.any())

    def test_a_ribbon_over_the_triangle_budget_is_refused(self):
        with patch('world_spline_carve.MAX_TRIANGLES', 100):
            with self.assertRaisesRegex(RigError, 'too many triangles'):
                carve(flat(resolution=41), [[-5, 0], [5, 0]], 1, 1)

    def test_a_refused_bend_names_a_width_that_works(self):
        terrain = flat()
        bend = [[-6, -5], [-2, 0], [3, 1], [6, 5]]
        with self.assertRaisesRegex(RigError, 'below about') as caught:
            carve(terrain, bend, 1, 3)
        allowed = float(str(caught.exception).split('below about ')[1].split()[0])
        self.assertGreater(allowed, 1.5)
        carve(terrain, bend, 1, allowed-1)


class SceneReuseTests(unittest.TestCase):
    def test_carved_heights_and_ribbon_feed_existing_scene_tools(self):
        from rig_gltf import export_geometry
        from rig_import import load_character_model
        from rig_obj import import_obj

        result = carve(Heightfield(seed=3), CURVED, 1, 2)
        parameters = dict(width=20, depth=20, resolution=33, elevation=2, heights=result.terrain.heights.tolist())
        placed = plan(dict(id='valley', version=1, seed=0, generator='terrain', parameters=parameters, budget=1))
        self.assertEqual(placed[0]['mesh'].obj(), result.terrain.mesh().obj())
        self.assertEqual(result.ribbon.obj(), carve(Heightfield(seed=3), CURVED, 1, 2).ribbon.obj())
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)/'road.obj'
            source.write_bytes(result.ribbon.obj())
            geometry = import_obj(source).geometry
            export_geometry(geometry, Path(temporary)/'road.glb', provenance={'fixture': True})
            road = load_character_model(Path(temporary)/'road.glb').geometry.meshes[0]
        self.assertEqual(len(road.triangles), len(result.ribbon.triangles))
        positions = np.asarray(road.positions, dtype=float)
        gap = positions[:, 1]-ground(result.terrain, positions)
        self.assertGreater(gap.min(), 0)
        self.assertLessEqual(gap.max(), .001)
        # glTF counts V from the top of the image.
        np.testing.assert_allclose(np.asarray(road.attributes['TEXCOORD_0'])[:, 1].min(), 1-result.length_m/2, atol=1e-3)


if __name__ == '__main__':
    unittest.main()
