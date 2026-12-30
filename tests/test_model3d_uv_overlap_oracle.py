"""Independent exact oracle for mixed wide and small UV triangle overlaps."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_models import Mesh
from uv_diagnostics import inspect_uvs


def cross(a, b, point):
    return ((b[0] - a[0]) * (point[1] - a[1])
            - (b[1] - a[1]) * (point[0] - a[0]))


def intersection(start, end, clip_start, clip_end):
    start_side = cross(clip_start, clip_end, start)
    end_side = cross(clip_start, clip_end, end)
    ratio = start_side / (start_side - end_side)
    return (start[0] + ratio * (end[0] - start[0]),
            start[1] + ratio * (end[1] - start[1]))


def clipped_polygon(subject, clip):
    """Clip convex polygons with exact rational line intersections."""
    polygon = [(Fraction(x), Fraction(y)) for x, y in subject]
    boundary = [(Fraction(x), Fraction(y)) for x, y in clip]
    if sum(a[0] * b[1] - b[0] * a[1]
           for a, b in zip(boundary, boundary[1:] + boundary[:1])) < 0:
        boundary.reverse()
    for clip_start, clip_end in zip(boundary, boundary[1:] + boundary[:1]):
        if not polygon:
            break
        output = []
        previous = polygon[-1]
        previous_inside = cross(clip_start, clip_end, previous) >= 0
        for current in polygon:
            current_inside = cross(clip_start, clip_end, current) >= 0
            if current_inside != previous_inside:
                output.append(intersection(previous, current, clip_start, clip_end))
            if current_inside:
                output.append(current)
            previous, previous_inside = current, current_inside
        polygon = output
    return polygon


def positive_area_overlap(first, second):
    polygon = clipped_polygon(first, second)
    twice_area = sum(a[0] * b[1] - b[0] * a[1]
                     for a, b in zip(polygon, polygon[1:] + polygon[:1]))
    return twice_area != 0


def oracle_count(triangles):
    return sum(positive_area_overlap(triangles[i], triangles[j])
               for i in range(len(triangles)) for j in range(i + 1, len(triangles)))


def fixture_triangles():
    # The first face spans the set; the next faces are contained, strip shaped,
    # touching, or disjoint despite intersecting bounding boxes. Remaining
    # integer-coordinate faces form a deterministic dense mixed-size workload.
    triangles = [
        ((0, 0), (120, 0), (0, 120)),
        ((8, 8), (20, 8), (8, 20)),
        ((28, 12), (42, 12), (35, 30)),
        ((5, 48), (110, 48), (55, 53)),
        ((48, 5), (53, 5), (53, 110)),
        ((20, 20), (30, 20), (20, 30)),
        ((30, 20), (40, 20), (30, 30)),  # shared boundary only
        ((70, 70), (90, 70), (70, 90)),
        ((89, 89), (100, 89), (89, 100)),  # boxes meet, interiors do not
        ((14, 58), (35, 58), (14, 79)),
        ((18, 62), (40, 62), (18, 84)),
    ]
    for row in range(8):
        for column in range(11):
            x, y = 2 + column * 10, 2 + row * 10
            width = 3 + (row * 7 + column * 5) % 13
            height = 4 + (row * 3 + column * 11) % 12
            if (row + column) % 2:
                triangles.append(((x, y), (x + width, y + 1), (x + 1, y + height)))
            else:
                triangles.append(((x, y), (x + width, y), (x, y + height)))
    return triangles


def mesh_for(triangles):
    coordinates = [point for triangle in triangles for point in triangle]
    uv = np.asarray(coordinates, dtype=np.int64)
    positions = np.column_stack((uv, np.zeros(len(uv), dtype=np.int64)))
    faces = np.arange(len(uv), dtype=np.int64).reshape((-1, 3))
    return Mesh('oracle-fixture', positions, faces, attributes={'TEXCOORD_0': uv})


class UVOverlapOracleTests(unittest.TestCase):
    def test_oracle_known_answers_include_zero_area_contact(self):
        triangle = ((0, 0), (8, 0), (0, 8))
        contained = ((1, 1), (3, 1), (1, 3))
        edge_touch = ((8, 0), (8, 8), (0, 8))
        separated_with_overlapping_boxes = ((7, 7), (10, 7), (7, 10))
        self.assertTrue(positive_area_overlap(triangle, contained))
        self.assertFalse(positive_area_overlap(triangle, edge_touch))
        self.assertFalse(positive_area_overlap(triangle, separated_with_overlapping_boxes))

    def test_mixed_wide_and_small_pairs_match_oracle_after_reordering(self):
        triangles = fixture_triangles()
        self.assertGreaterEqual(len(triangles), 90)
        expected = oracle_count(triangles)
        self.assertGreater(expected, 0)
        permutations = (
            list(range(len(triangles))),
            list(reversed(range(len(triangles)))),
            list(range(17, len(triangles))) + list(range(17)),
        )
        for order in permutations:
            for reverse_winding in (False, True):
                with self.subTest(first=order[0], reverse_winding=reverse_winding):
                    reordered = [triangles[index] for index in order]
                    if reverse_winding:
                        reordered = [tuple(reversed(triangle)) for triangle in reordered]
                    self.assertEqual(oracle_count(reordered), expected)
                    actual = inspect_uvs(mesh_for(reordered))['overlapping_triangle_pairs']
                    self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
