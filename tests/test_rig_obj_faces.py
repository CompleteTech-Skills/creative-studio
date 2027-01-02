"""OBJ face corner resolution and expansion contracts."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError
from rig_obj import _expand_obj_face, _resolve_obj_face, import_obj


class ObjFaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def import_text(self, text, *, geometry_only=False, limits=None):
        path = self.root / 'face.obj'
        path.write_text(text, encoding='utf-8')
        return import_obj(path, geometry_only=geometry_only,
                          limits={**DEFAULT_LIMITS, **(limits or {})})

    def assert_error_code(self, text, code, **kwargs):
        with self.assertRaises(RigError) as error:
            self.import_text(text, **kwargs)
        self.assertEqual(error.exception.report['code'], code)

    @staticmethod
    def polygon(indexes):
        lines = [
            'o panel', 'g front',
            'v 0 0 0', 'v 2 0 0', 'v 2 2 0', 'v 1 1 0', 'v 0 2 0',
            'vt 0 0', 'vt 1 0', 'vt 1 1', 'vt .5 .5', 'vt 0 1',
            'vn 0 0 1',
            'f ' + ' '.join(f'{index}/{uv}/1' for index, uv in zip(indexes, indexes)),
        ]
        return '\n'.join(lines) + '\n'

    def test_positive_and_relative_concave_faces_preserve_attributes_and_winding(self):
        for geometry_only in (False, True):
            positive = self.import_text(self.polygon(range(1, 6)), geometry_only=geometry_only)
            relative = self.import_text(self.polygon(range(-5, 0)), geometry_only=geometry_only)
            left = positive.geometry.meshes[0]
            right = relative.geometry.meshes[0]
            np.testing.assert_array_equal(left.positions, right.positions)
            np.testing.assert_array_equal(left.triangles, right.triangles)
            self.assertEqual(set(left.attributes), set(right.attributes))
            for name in left.attributes:
                np.testing.assert_array_equal(left.attributes[name], right.attributes[name])
            self.assertEqual(left.material, right.material)
            self.assertEqual(left.triangles.shape, (3, 3))
            # Each emitted triangle retains the face's counter-clockwise winding.
            for triangle in left.triangles:
                points = left.positions[triangle]
                self.assertGreater(np.cross(points[1] - points[0], points[2] - points[0])[2], 0)

    def test_negative_indices_are_relative_to_counts_at_face_line(self):
        before = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n'
        after = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\nv 99 99 99\n'
        first = self.import_text(before).geometry.meshes[0]
        second = self.import_text(after).geometry.meshes[0]
        np.testing.assert_array_equal(first.positions, second.positions)
        np.testing.assert_array_equal(first.triangles, second.triangles)

    def test_extracted_face_helpers_keep_corner_tuples_and_winding(self):
        face = _resolve_obj_face(['-3/1/1', '-2/2/1', '-1/3/1'], 3, 3, 1)
        self.assertEqual(face, [(0, 0, 0), (1, 1, 0), (2, 2, 0)])
        expanded = _expand_obj_face(face, [[0, 0, 0], [1, 0, 0], [0, 1, 0]], False)
        self.assertEqual(expanded, [[(0, 0, 0), (1, 1, 0), (2, 2, 0)]])

    def test_missing_positions_partial_attributes_and_invalid_indices_keep_codes(self):
        self.assert_error_code('vt 0 0\nf /1 /1 /1\n', 'RIG_OBJ_INDEX')
        partial_uv = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/1 2 3\n'
        self.assert_error_code(partial_uv, 'RIG_OBJ_UV')
        partial_normals = ('v 0 0 0\nv 1 0 0\nv 0 1 0\n'
                           'vn 0 0 1\nf 1//1 2 3//1\n')
        self.assert_error_code(partial_normals, 'RIG_OBJ_NORMAL')
        self.assert_error_code('v 0 0 0\nv 1 0 0\nf 1 2 3\n', 'RIG_OBJ_INDEX')
        self.assert_error_code('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 2 3\n', 'RIG_OBJ_INDEX')

    def test_triangle_budget_boundary_is_checked_before_face_expansion(self):
        triangle = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n'
        self.import_text(triangle, limits={'triangles': 1})
        quad = 'v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n'
        self.assert_error_code(quad, 'RIG_LIMIT_TRIANGLES', limits={'triangles': 1})

    def test_geometry_only_workspace_budget_boundary(self):
        triangle = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n'
        raw_size = len(triangle.encode())
        self.import_text(triangle, geometry_only=True,
                         limits={'memory_bytes': 32 * raw_size + 2048})
        self.assert_error_code(triangle, 'RIG_LIMIT_MEMORY', geometry_only=True,
                               limits={'memory_bytes': 32 * raw_size + 2047})


if __name__ == '__main__':
    unittest.main()
