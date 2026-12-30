"""Geometric acceptance for the offline unfold and panel-fold contracts."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from packaging_fold3d import evaluate_panels
from packaging_unfold import unfold
from scene3d_geometry import Mesh


def asymmetric_tetrahedron():
    # Outward wound, closed, and deliberately not symmetric in edge lengths.
    return Mesh([[0, 0, 0], [1.7, 0, 0], [.2, 1.1, 0], [.4, .3, 1.4]],
                [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])


def coplanar_pair():
    return Mesh([[0, 0, 0], [1.3, 0, 0], [1.3, 0, .8], [0, 0, .8]],
                [[0, 1, 2], [0, 2, 3]])


def signed_area(points):
    return sum(a[0] * b[1] - b[0] * a[1]
               for a, b in zip(points, points[1:] + points[:1])) / 2


def signed_volume(mesh):
    return sum(float(np.dot(mesh.vertices[a], np.cross(mesh.vertices[b], mesh.vertices[c])))
               for a, b, c in mesh.triangles) / 6


def positive_overlap_area(first, second):
    """Independent convex clipping oracle; edge contact has zero area."""
    polygon = list(first)
    for a, b in zip(second, second[1:] + second[:1]):
        clipped = []
        if not polygon:
            return 0.0
        for p, q in zip(polygon, polygon[1:] + polygon[:1]):
            side_p = (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])
            side_q = (b[0]-a[0])*(q[1]-a[1]) - (b[1]-a[1])*(q[0]-a[0])
            if (side_p < 0) != (side_q < 0):
                t = side_p / (side_p - side_q)
                clipped.append((p[0] + t*(q[0]-p[0]), p[1] + t*(q[1]-p[1])))
            if side_q >= 0:
                clipped.append(q)
        polygon = clipped
    return abs(signed_area(polygon)) if len(polygon) >= 3 else 0.0


def align_properly(source, target):
    """Rigidly map source to target with a proper rotation, never a reflection."""
    source, target = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source-source_center).T @ (target-target_center))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return rotation, target_center - source_center @ rotation


def panel_tree(island):
    """Map each face to one triangular panel and each crease to its tree hinge."""
    root = island.faces[0]
    panels = {'face-' + str(root.face_index):
              {'vertices': root.points, 'parent': None, 'hinge': None}}
    angles = {}
    by_face = {face.face_index: face for face in island.faces}
    # Unfold emits a rooted breadth-first tree; process by repeatedly adding
    # creases whose parents have already been translated.
    pending = list(island.creases)
    while pending:
        progress = False
        for crease in pending[:]:
            parent_name = 'face-' + str(crease.parent_face)
            if parent_name not in panels:
                continue
            parent = by_face[crease.parent_face]
            coords = dict(zip(parent.vertex_indices, parent.points))
            child = by_face[crease.child_face]
            child_name = 'face-' + str(crease.child_face)
            panels[child_name] = {
                'vertices': child.points,
                'parent': parent_name,
                'hinge': (coords[crease.edge[0]], coords[crease.edge[1]]),
            }
            # Sheet (x,y) maps to XZ as (x,0,y). Keep the directed hinge and
            # signed angle together: this mapping makes the evaluator's
            # right-hand hinge rotation reproduce the source dihedral sign.
            angles[child_name] = sheet_angle_to_xz(crease.angle)
            pending.remove(crease)
            progress = True
        if not progress:
            raise AssertionError('crease records do not form a rooted panel tree')
    return panels, angles


def sheet_angle_to_xz(angle):
    """Convert unfold's directed sheet angle to the evaluator's XZ frame."""
    # Mapping both the sheet points and the directed hinge to (x,0,y) leaves
    # the parameter angle unchanged; reversing either alone would invert it.
    return float(angle)


class PackagingGeometricRoundTripTests(unittest.TestCase):
    def test_module_is_routed_to_the_model3d_test_gate(self):
        self.assertTrue(Path(__file__).name.startswith('test_model3d_'))

    def check_round_trip(self, mesh, require_nonzero_fold=False):
        islands = unfold(mesh)
        self.assertEqual(islands, unfold(mesh))
        original = np.asarray(mesh.vertices, dtype=float)
        saw_nonzero = False
        for island in islands:
            self.assertEqual(len(island.creases), len(island.faces) - 1)
            for index, face in enumerate(island.faces):
                self.assertGreater(signed_area(list(face.points)), 0)
                for other in island.faces[index+1:]:
                    self.assertLessEqual(positive_overlap_area(list(face.points), list(other.points)), 1e-10)

            panels, angles = panel_tree(island)
            saw_nonzero |= any(abs(angle) > 1e-8 for angle in angles.values())
            folded = evaluate_panels(panels, angles, unit_scale=1.0)
            # Keep a separate record per indexed face corner: cut vertices are
            # duplicated across panels, while hinges must still coincide.
            source_corners, folded_corners, corner_records = [], [], []
            for face in island.faces:
                name = 'face-' + str(face.face_index)
                for corner, (vertex_index, point) in enumerate(zip(face.vertex_indices, folded[name])):
                    source_corners.append(original[vertex_index])
                    folded_corners.append(point)
                    corner_records.append((face.face_index, corner, vertex_index))

            rotation, offset = align_properly(folded_corners, source_corners)
            self.assertAlmostEqual(float(np.linalg.det(rotation)), 1.0, places=9)
            aligned = np.asarray(folded_corners) @ rotation + offset
            # Independent positional parity check for every indexed corner.
            errors = np.linalg.norm(aligned - np.asarray(source_corners), axis=1)
            self.assertLess(float(errors.max()), 1e-8)
            # Independent orientation check: corresponding wound triangle
            # normals must agree, preventing a reflected shell from passing on
            # pairwise distances alone.
            for face in island.faces:
                positions = [i for i, record in enumerate(corner_records) if record[0] == face.face_index]
                actual = aligned[positions]
                expected = original[list(face.vertex_indices)]
                n_actual = np.cross(actual[1]-actual[0], actual[2]-actual[0])
                n_expected = np.cross(expected[1]-expected[0], expected[2]-expected[0])
                self.assertGreater(float(np.dot(n_actual, n_expected)), 0)

            # Every shared hinge endpoint and every duplicate cut vertex must
            # land at the same source vertex after the island alignment.
            for vertex_index in set(i for f in island.faces for i in f.vertex_indices):
                duplicates = [aligned[position] for position, record in enumerate(corner_records)
                              if record[2] == vertex_index]
                # The source index may have more than two panel copies.
                for point in duplicates:
                    self.assertLess(float(np.linalg.norm(point-original[vertex_index])), 1e-8)

            # A reversed nonzero crease must be observably wrong, not silently
            # accepted by the same geometric acceptance path.
            if any(abs(value) > 1e-8 for value in angles.values()):
                wrong = dict(angles)
                name = next(key for key, value in wrong.items() if abs(value) > 1e-8)
                wrong[name] = -wrong[name]
                wrong_pose = evaluate_panels(panels, wrong, unit_scale=1.0)
                wrong_corners = [point for face in island.faces
                                 for point in wrong_pose['face-' + str(face.face_index)]]
                wrong_rotation, wrong_offset = align_properly(wrong_corners, source_corners)
                wrong_aligned = np.asarray(wrong_corners) @ wrong_rotation + wrong_offset
                wrong_error = np.linalg.norm(wrong_aligned-np.asarray(source_corners), axis=1)
                self.assertGreater(float(wrong_error.max()), 1e-5)
        if require_nonzero_fold:
            self.assertTrue(saw_nonzero)

    def test_asymmetric_closed_mesh_unfolds_and_refolds(self):
        mesh = asymmetric_tetrahedron()
        self.assertGreater(signed_volume(mesh), 0)
        self.check_round_trip(mesh, require_nonzero_fold=True)

    def test_coplanar_triangles_remain_flat_and_round_trip(self):
        mesh = coplanar_pair()
        islands = unfold(mesh)
        self.assertEqual(len(islands), 1)
        self.assertTrue(all(abs(crease.angle) < 1e-12 for crease in islands[0].creases))
        self.check_round_trip(mesh)


if __name__ == '__main__':
    unittest.main()
