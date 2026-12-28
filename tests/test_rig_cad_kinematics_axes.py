import sys
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Geometry, Mesh
import cad_kinematics_axes as axes
from cad_kinematics_axes import find_revolute_axes


def cylinder(radius, levels, center=(0, 0, 0), count=64):
    angles = np.arange(count) * (2 * np.pi / count)
    return np.array([[radius * np.cos(a) + center[0], radius * np.sin(a) + center[1],
                      z + center[2]] for z in levels for a in angles])


def mesh(name, vertices):
    return Mesh(name, vertices, np.empty((0, 3), dtype=int))


def fixture(short=False, eccentric=0):
    # Two separated clevis ears and an overlapping pin, in metres.
    levels = [-.006, -.004, .004, .006] if short else [-.03, -.02, .02, .03]
    pin_levels = [-.007, 0, .007] if short else [-.035, 0, .035]
    clevis = np.concatenate([cylinder(.01, levels), cylinder(.02, levels)])
    pin = cylinder(.0098, pin_levels, (eccentric, 0, 0))
    axis = np.array([.3, -.4, .866025403784]); axis /= np.linalg.norm(axis)
    u = np.cross(axis, [0, 1, 0]); u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    rot = np.column_stack((u, v, axis))
    origin = np.array([.42, -.17, .31])
    return Geometry([mesh('clevis', clevis @ rot.T + origin),
                     mesh('pin', pin @ rot.T + origin)]), axis, origin


class AxisTests(unittest.TestCase):
    def test_rotated_translated_clevis_and_short_wide(self):
        for short in (False, True):
            geometry, axis, origin = fixture(short)
            result = find_revolute_axes(geometry)
            self.assertEqual(len(result), 1)
            joint = result[0]
            self.assertEqual(joint['parts'], ['clevis', 'pin'])
            direction = np.array(joint['axis_direction'])
            self.assertAlmostEqual(np.linalg.norm(direction), 1)
            self.assertGreaterEqual(direction[np.argmax(abs(direction))], 0)
            self.assertGreater(abs(direction @ axis), np.cos(np.deg2rad(1)))
            delta = np.array(joint['axis_point']) - origin
            self.assertLess(np.linalg.norm(np.cross(delta, axis)), .001)
            self.assertLess(joint['rms_residual_m'], .001)
            self.assertEqual(joint['evidence']['source'], 'geometry-fit')
            self.assertEqual(joint['uncertainties'][0]['resolution'], 'pending')
            self.assertEqual(joint, find_revolute_axes(geometry)[0])

    def test_flat_eccentric_and_sparse_are_rejected(self):
        geometry, _, _ = fixture(eccentric=.004)
        self.assertEqual(find_revolute_axes(geometry), [])
        flat = cylinder(.01, [0])
        self.assertEqual(find_revolute_axes(Geometry([mesh('a', flat), mesh('b', flat)])), [])
        sparse = cylinder(.01, [-.01, .01], count=3)
        self.assertEqual(find_revolute_axes(Geometry([mesh('a', sparse), mesh('b', sparse)])), [])

    def test_tilted_flat_ring_against_pin(self):
        angle = np.deg2rad(5)
        rotation = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)],
                             [0, np.sin(angle), np.cos(angle)]])
        flat = cylinder(.01, [0]) @ rotation.T
        pin = cylinder(.0098, [-.003, .003])
        self.assertEqual(find_revolute_axes(Geometry([mesh('flat', flat), mesh('pin', pin)])), [])

    def test_short_cylinder_axes_must_align(self):
        levels = [-.001, .001]
        angle = np.deg2rad(5)
        rotation = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)],
                             [0, np.sin(angle), np.cos(angle)]])
        bore = cylinder(.01, levels)
        pin = cylinder(.0098, levels)
        for first, second, expected in [(bore, pin, 1), (bore @ rotation.T, pin, 0),
                                        (bore, pin @ rotation.T, 0),
                                        (bore @ rotation.T, pin @ rotation.T, 1)]:
            geometry = Geometry([mesh('bore', first), mesh('pin', second)])
            with self.subTest(expected=expected):
                self.assertEqual(len(find_revolute_axes(geometry)), expected)

    def test_point_cloud_ears_do_not_bridge_gap(self):
        ears = mesh('ears', cylinder(.01, [-.03, -.02, .02, .03]))
        for length, expected in [(.015, 0), (.019, 0), (.035, 1)]:
            pin = mesh('pin', cylinder(.0098, [-length, length]))
            for budget in (4096, 180):
                with self.subTest(length=length, budget=budget):
                    result = find_revolute_axes(Geometry([ears, pin]), max_vertices=budget)
                    self.assertEqual(len(result), expected)

    def test_ambiguous_point_cloud_gaps_do_not_support_a_pin(self):
        # Each ear is 3 mm thick. Even a gap narrower than an ear can
        # contain the entire short pin without either end touching.
        for half_gap in (.0025, .0015, .001):
            edge = half_gap + .003
            ears = mesh('ears', cylinder(.01, [-edge, -half_gap, half_gap, edge]))
            for length, expected in [(half_gap - .0005, 0), (edge + .0005, 1)]:
                pin = mesh('pin', cylinder(.0098, [-length, length]))
                for budget in (4096, 180):
                    with self.subTest(half_gap=half_gap, length=length, budget=budget):
                        result = find_revolute_axes(Geometry([ears, pin]), max_vertices=budget)
                        self.assertEqual(len(result), expected)

    def test_outer_cuts_do_not_hide_a_point_cloud_gap(self):
        # The 8 mm gaps isolate the two inner rings as a plausible band.
        # Only those rings survive proximity clipping for the short pin.
        ears = mesh('ears', cylinder(.01, [-.010, -.009, -.001, .001, .009, .010]))
        # A pin flush with both inner rings still only touches the ears.
        for length, expected in [(.0005, 0), (.001, 0), (.011, 1)]:
            pin = mesh('pin', cylinder(.0098, [-length, length]))
            for parts in ([ears, pin], [pin, ears]):
                for budget in (4096, 180):
                    with self.subTest(length=length, first=parts[0].id, budget=budget):
                        result = find_revolute_axes(Geometry(parts), max_vertices=budget)
                        self.assertEqual(len(result), expected)

    def test_one_outer_cut_cannot_supply_axial_support(self):
        # Only the lower ear has a large spacing change. A pin ending
        # flush with one ring still has no overlap with either ear.
        center = (.42, -.17, .31)
        ears = mesh('ears', cylinder(.01, [-.010, -.009, -.001, .001, .004], center))
        pin = mesh('pin', cylinder(.0098, [-.001, 0], center))
        self.assertEqual(find_revolute_axes(Geometry([ears, pin])), [])

    def test_gap_can_hide_a_thinner_matching_pin(self):
        # A 0.46 mm pin qualifies at 9.1 mm radius and fits inside a
        # 0.48 mm gap, below the 10 mm bore's own 0.5 mm minimum span.
        ears = mesh('ears', cylinder(.01, [-.00324, -.00024, .00024, .00324]))
        for length, expected in [(.00023, 0), (.0035, 1)]:
            pin = mesh('pin', cylinder(.0091, [-length, length]))
            with self.subTest(length=length):
                self.assertEqual(len(find_revolute_axes(Geometry([pin, ears]))), expected)

    def test_pin_between_thin_ears(self):
        pin = mesh('pin', cylinder(.0098, [-.0015, .0015]))
        for thickness in (.00008, .00001):
            edge = .002 + thickness
            ears = mesh('ears', cylinder(.01, [-edge, -.002, .002, edge]))
            with self.subTest(thickness=thickness):
                self.assertEqual(find_revolute_axes(Geometry([ears, pin])), [])

    def test_single_precision_end_rings_stay_together(self):
        angle = np.deg2rad(31)
        rotation = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)],
                             [0, np.sin(angle), np.cos(angle)]])
        parts = [mesh(name, (cylinder(radius, [-.002, .002]) @ rotation.T
                             + [.42, -.17, .31]).astype(np.float32))
                 for name, radius in [('bore', .01), ('pin', .0098)]]
        self.assertEqual(len(find_revolute_axes(Geometry(parts))), 1)

    def test_dense_point_cloud_ears_do_not_bridge_gap(self):
        band = np.linspace(.02, .021, 20)
        ears = mesh('ears', cylinder(.01, np.concatenate([-band, band]), count=32))
        for length, expected in [(.015, 0), (.025, 1)]:
            pin = mesh('pin', cylinder(.0098, [-length, length]))
            with self.subTest(length=length):
                self.assertEqual(len(find_revolute_axes(Geometry([ears, pin]))), expected)

    def test_disconnected_meshed_ears_do_not_bridge_gap(self):
        count = 64
        def surface(levels):
            vertices = cylinder(.01, levels, count=count)
            faces = []
            for k in range(len(levels) - 1):
                for i in range(count):
                    a, b = k * count + i, k * count + (i + 1) % count
                    faces.extend([(a, b, a + count), (b, b + count, a + count)])
            return vertices, np.array(faces)
        low, low_faces = surface([-.03, -.02])
        high, high_faces = surface([.02, .03])
        ears = Mesh('ears', np.concatenate([low, high]),
                    np.concatenate([low_faces, high_faces + len(low)]))
        for levels, expected in [([-.015, .015], 0), ([-.035, .035], 1)]:
            vertices, faces = surface(levels)
            pin = Mesh('pin', vertices * np.array([.98, .98, 1]), faces)
            with self.subTest(levels=levels):
                self.assertEqual(len(find_revolute_axes(Geometry([ears, pin]))), expected)

    def test_connected_stepped_bore_does_not_bridge_gap(self):
        count = 64
        def rings(radii, levels):
            vertices = np.concatenate([cylinder(r, [z], count=count)
                                       for r, z in zip(radii, levels)])
            faces = []
            for k in range(len(levels) - 1):
                for i in range(count):
                    a, b = k * count + i, k * count + (i + 1) % count
                    faces.extend([(a, b, a + count), (b, b + count, a + count)])
            return vertices, np.array(faces)
        for step_radius, pin_radius in ((.015, .0098), (.04, .0098), (.01035, .0092)):
            vertices, faces = rings([.01, .01, step_radius, step_radius, .01, .01],
                                    [-.03, -.02, -.02, .02, .02, .03])
            bore = Mesh('bore', vertices, faces)
            for levels, expected in [([-.018, .018], 0), ([-.035, .035], 1)]:
                vertices, faces = rings([pin_radius, pin_radius], levels)
                pin = Mesh('pin', vertices, faces)
                for budget in (4096, 300):
                    with self.subTest(step_radius=step_radius, levels=levels, budget=budget):
                        self.assertEqual(len(find_revolute_axes(Geometry([bore, pin]),
                                                                max_vertices=budget)), expected)

    def test_small_step_in_point_cloud(self):
        bore = mesh('bore', np.concatenate([
            cylinder(.01, [-.03, -.02, .02, .03]),
            cylinder(.0101, [-.02, -.01, 0, .01, .02]),
        ]))
        for length, expected in [(.018, 0), (.035, 1)]:
            pin = mesh('pin', cylinder(.00906, [-length, length]))
            with self.subTest(length=length):
                self.assertEqual(len(find_revolute_axes(Geometry([bore, pin]))), expected)

    def test_repeated_bands_only_compare_overlapping_patches(self):
        bands = 128
        levels = [i * .005 + dz for i in range(bands) for dz in (0, .001)]
        vertices = cylinder(.01, levels, count=16)
        geometry = Geometry([mesh(str(i), vertices) for i in range(4)])
        original = np.cross
        calls = 0

        def count_cross(a, b):
            nonlocal calls
            calls += 1
            # Fail fast if even the first pair does a full Cartesian product.
            self.assertLess(calls, bands * bands)
            return original(a, b)

        with patch.object(axes.np, 'cross', count_cross), \
                patch.object(axes, '_MAX_PATCH_COMPARISONS', 6 * bands):
            # The first three pairs already fit all four parts. Further
            # pairs use cached sections, so only offset calls should differ.
            self.assertEqual(len(find_revolute_axes(geometry, max_pairs=3)), 3)
            initial = calls
            calls = 0
            self.assertEqual(len(find_revolute_axes(geometry)), 6)
            self.assertEqual(calls - initial, 3 * bands)

    def test_patch_budget_stops_before_incomplete_pair(self):
        vertices = cylinder(.01, [-.003, .003], count=16)
        geometry = Geometry([mesh(str(i), vertices) for i in range(3)])
        axis = np.array([0., 0., 1.])

        def sections(points, direction, *args):
            if abs(direction @ axis) < .99:
                return []
            # The nested intervals overlap both partners. Two of the four
            # comparisons fail the radius test and must still cost work.
            return [axes._Patch(np.array([.0001, 0., 0.]), .01, 0., -.001, .001, axis),
                    axes._Patch(np.zeros(3), .02, 0., -.003, .003, axis)]

        with patch.object(axes, '_sections', sections):
            for limit, completed in [(3, 0), (4, 1), (7, 1), (8, 2), (12, 3)]:
                with self.subTest(limit=limit), patch.object(axes, '_MAX_PATCH_COMPARISONS', limit):
                    result = find_revolute_axes(geometry)
                    self.assertEqual([joint['parts'] for joint in result],
                                     [['0', '1'], ['0', '2'], ['1', '2']][:completed])
                    # The first listed patch wins ties even though it starts later.
                    for joint in result:
                        self.assertEqual(joint['axis_point'], [.0001, 0., 0.])

    def test_topology_partition_and_reuse(self):
        count = 32
        faces = []
        for i in range(count):
            j = (i + 1) % count
            faces.extend([(i, j, i + count), (j, j + count, i + count)])
        # Interleave the faces of three disconnected sleeves.
        vertices = np.concatenate([cylinder(.01, [z - .01, z + .01], count=count)
                                   for z in (-.04, 0, .04)])
        triangles = np.array([np.array(face) + k * 2 * count
                              for face in faces for k in range(3)])
        parts = [Mesh(str(i), vertices, triangles) for i in range(8)]
        visits = []

        def record(local_faces, members, indices):
            visits.append((len(local_faces), len(members)))
            return original(local_faces, members, indices)

        original = axes._surface_labels
        with patch.object(axes, '_surface_labels', record):
            self.assertEqual(len(find_revolute_axes(Geometry(parts[:2]))), 1)
            pair_visits = sum(n for n, _ in visits)
            visits.clear()
            with patch.object(axes, '_sections', wraps=axes._sections) as sections:
                self.assertEqual(len(find_revolute_axes(Geometry(parts))), 28)
        self.assertEqual(set(visits), {(len(faces), 2 * count)})
        # Three components and three directions per mesh. Radial groups
        # can vary, but total triangle visits should grow only with parts.
        self.assertEqual(sections.call_count, 3 * 3 * len(parts))
        self.assertEqual(sum(n for n, _ in visits), 4 * pair_visits)

    def test_topology_budget_stops_before_incomplete_pair(self):
        count = 16
        # The short cylinder's axial direction is tried first. Exhausting
        # work on a later direction must discard that pair's earlier fit.
        vertices = cylinder(.01, [-.003, .003], count=count)
        triangles = np.array([(i, (i + 1) % count, i + count) for i in range(count)])
        parts = [Mesh(str(i), vertices, triangles) for i in range(12)]
        original = axes._surface_labels
        with patch.object(axes, '_surface_labels', wraps=original) as scans:
            first = find_revolute_axes(Geometry(parts), max_pairs=1)
        self.assertEqual(len(first), 1)
        # Count partitioning, three projections and each group's edge passes.
        partition = len(vertices) + 2 * len(triangles)
        group = len(vertices) + 3 * len(triangles)
        first_cost = 2 * (partition + 3 * len(vertices)) + scans.call_count * group
        first_scans = scans.call_count
        # Stop just before or just after scanning the third part's axial group.
        for extra in (0, 1):
            limit = first_cost + partition + len(vertices) + group - 1 + extra
            with patch.object(axes, '_MAX_TOPOLOGY_WORK', limit), \
                    patch.object(axes, '_surface_labels', wraps=original) as scans:
                self.assertEqual(find_revolute_axes(Geometry(parts)), first)
            self.assertEqual(scans.call_count, first_scans + extra)

    def test_limits_and_distant_parts(self):
        geometry, _, _ = fixture()
        geometry.meshes.append(mesh('distant', geometry.meshes[1].positions + 10))
        self.assertEqual(len(find_revolute_axes(geometry)), 1)
        self.assertEqual(find_revolute_axes(geometry, max_pairs=0), [])
        with self.assertRaises(ValueError):
            find_revolute_axes(geometry, max_vertices=7)


if __name__ == '__main__':
    unittest.main()
