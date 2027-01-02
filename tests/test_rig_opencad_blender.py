import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from opencad_blender import build_part_plan
from opencad_step import TessellatedPart, prepare_parts


def prepared(*parts):
    return prepare_parts(parts, unit='m', linear_deflection=0.1, angular_deflection=0.1)


class PartPlanTests(unittest.TestCase):
    def test_touching_solids_keep_separate_objects_and_edge_namespaces(self):
        result = build_part_plan(prepared(
            TessellatedPart('left', [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)]),
            TessellatedPart('right', [(1, 0, 0), (0, 0, 0), (1, 0, 1)], [(0, 1, 2)])))
        self.assertEqual([row['name'] for row in result['objects']], ['left', 'right'])
        self.assertEqual([row['material_slot'] for row in result['objects']], [0, 1])
        self.assertTrue(all(row['sharp_edges'] == [] for row in result['objects']))

    def test_planar_triangulation_diagonal_is_not_sharp(self):
        result = build_part_plan(prepared(TessellatedPart(
            'plate', [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
            [(0, 1, 2), (0, 2, 3)])))
        self.assertEqual(result['objects'][0]['sharp_edges'], [])

    def test_right_angle_at_default_threshold_and_shallow_bevel(self):
        positions = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
        right = build_part_plan(prepared(TessellatedPart(
            'corner', positions, [(0, 1, 2), (1, 0, 3)])))
        self.assertEqual(right['objects'][0]['sharp_edges'], [[0, 1]])
        y = -math.tan(math.radians(70))
        shallow = build_part_plan(prepared(TessellatedPart(
            'bevel', [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, y, 1)],
            [(0, 1, 2), (1, 0, 3)])))
        self.assertEqual(shallow['objects'][0]['sharp_edges'], [])

    def test_tilted_faces_on_both_sides_of_threshold(self):
        # Both face normals have multiple nonzero components, so their
        # max-component-scaled vectors are not Euclidean unit vectors.
        for angle, expected in ((34, []), (36, [[0, 1]]), (60, [[0, 1]])):
            with self.subTest(angle=angle):
                first = math.radians(45)
                second = math.radians(45 + angle)
                positions = [(0, 0, 0), (1, 0, 0),
                             (0, math.cos(first), math.sin(first)),
                             (0, -math.cos(second), -math.sin(second))]
                result = build_part_plan(prepared(TessellatedPart(
                    'tilted', positions, [(0, 1, 2), (1, 0, 3)])))
                self.assertEqual(result['objects'][0]['sharp_edges'], expected)

    def test_invalid_angles_and_mismatched_records_are_rejected(self):
        value = prepared(TessellatedPart('part', [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [(0, 1, 2)]))
        for angle in (-1, 180.1, float('nan'), float('inf'), 10**400, True):
            with self.subTest(angle=angle), self.assertRaises(ValueError):
                build_part_plan(value, crease_angle_deg=angle)
        bad = copy.deepcopy(value)
        bad.parts[0]['name'] = 'other'
        with self.assertRaises(ValueError):
            build_part_plan(bad)
        bad = copy.deepcopy(value)
        bad.parts[0]['vertices'] += 1
        with self.assertRaises(ValueError):
            build_part_plan(bad)
        for key, replacement in (('id', 'other-id'),
                                 ('bounds_m', {'minimum': [0, 0, 0], 'maximum': [2, 1, 0]})):
            bad = copy.deepcopy(value)
            bad.parts[0][key] = replacement
            with self.subTest(field=key), self.assertRaises(ValueError):
                build_part_plan(bad)

    def test_degenerate_face_has_explicit_diagnostic(self):
        value = prepared(TessellatedPart(
            'bad-face', [(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(0, 1, 2)]))
        with self.assertRaisesRegex(ValueError, '(?i)degenerate'):
            build_part_plan(value)

    def test_nonmanifold_edge_has_explicit_diagnostic(self):
        value = prepared(TessellatedPart(
            'ambiguous', [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)],
            [(0, 1, 2), (1, 0, 3), (0, 1, 4)]))
        result = build_part_plan(value)
        self.assertIn('ambiguous-nonmanifold-edge', repr(result['diagnostics']))

    def test_prepared_geometry_is_unchanged(self):
        value = prepared(TessellatedPart(
            'corner', [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
            [(0, 1, 2), (1, 0, 3)]))
        positions = value.geometry.meshes[0].positions.copy()
        triangles = value.geometry.meshes[0].triangles.copy()
        records = copy.deepcopy(value.parts)
        build_part_plan(value)
        self.assertEqual(value.parts, records)
        self.assertTrue((value.geometry.meshes[0].positions == positions).all())
        self.assertTrue((value.geometry.meshes[0].triangles == triangles).all())


if __name__ == '__main__':
    unittest.main()
