"""Geometry and shading of symmetric rounded and stepped glyph bevels."""
from collections import Counter
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from typography_3d import extrude_rings
from typography_contracts import bevel_steps, LIMITS


OUTER = [(0, 0), (.02, 0), (.02, .03), (0, .03)]
COUNTER = [(.006, .006), (.014, .006), (.014, .024), (.006, .024)]
ACUTE = [(0, 0), (.004, 0), (.006, .003)]
DEPTH = .008
BEVEL = .001


def preset(profile, segments=4, depth=BEVEL):
    return dict(bevel_depth_m=depth, bevel_segments=segments,
                bevel_profile=profile, miter_limit=2.5)


def rounded(point):
    return tuple(round(value, 12) for value in point)


class GlyphProfileTests(unittest.TestCase):
    def assert_solid(self, mesh):
        edges = Counter()
        volume = 0
        for key in ('normals', 'corner_normals', 'uvs'):
            self.assertEqual(len(mesh[key]), len(mesh['faces']))
        for face, normal, corners, uvs in zip(mesh['faces'], mesh['normals'],
                                               mesh['corner_normals'], mesh['uvs']):
            edges.update(zip(face, face[1:] + face[:1]))
            a, b, c = (mesh['positions'][i] for i in face)
            ab = [y - x for x, y in zip(a, b)]
            ac = [y - x for x, y in zip(a, c)]
            cross = (ab[1]*ac[2] - ab[2]*ac[1], ab[2]*ac[0] - ab[0]*ac[2],
                     ab[0]*ac[1] - ab[1]*ac[0])
            # Horizontal ledges and caps must point away from the midplane,
            # independently of the normals computed from the same winding.
            if a[2] == b[2] == c[2]:
                self.assertGreater(cross[2] * (a[2] - DEPTH / 2), 0)
            volume += math.sumprod(a, cross) / 6
            self.assertEqual(len(corners), 3)
            for vector in (normal, *corners):
                self.assertAlmostEqual(math.hypot(*vector), 1)
                self.assertGreater(math.sumprod(vector, cross), 0)
            self.assertEqual(len(uvs), 3)
            self.assertTrue(all(0 <= v <= 1 for uv in uvs for v in uv))
        for a, b in edges:
            self.assertEqual((edges[a, b], edges[b, a]), (1, 1))
        self.assertGreater(volume, 0)
        return volume

    def test_every_rectangle_ring_matches_the_contract_on_both_sides(self):
        for profile in ('fillet', 'step'):
            for segments in (1, 4, LIMITS['bevel_segments']):
                with self.subTest(profile=profile, segments=segments):
                    spec = preset(profile, segments)
                    mesh = extrude_rings([OUTER], DEPTH, spec)
                    expected = Counter(
                        rounded((x, y, z))
                        for inward, axial in bevel_steps(spec)
                        for z in (BEVEL - axial, DEPTH - BEVEL + axial)
                        for x in (inward, .02 - inward)
                        for y in (inward, .03 - inward))
                    self.assertEqual(Counter(map(rounded, mesh['positions'])), expected)
                    self.assert_solid(mesh)

    def test_counter_expands_into_the_stroke_and_has_outward_winding(self):
        # The input rings have the same winding, with the hole first.
        for profile in ('fillet', 'step'):
            with self.subTest(profile=profile):
                spec = preset(profile)
                mesh = extrude_rings([COUNTER, OUTER], DEPTH, spec)
                positions = set(map(rounded, mesh['positions']))
                steps = bevel_steps(spec)
                for inward, axial in steps:
                    for z in (BEVEL - axial, DEPTH - BEVEL + axial):
                        for x in (.006 - inward, .014 + inward):
                            for y in (.006 - inward, .024 + inward):
                                self.assertIn(rounded((x, y, z)), positions)

                # The quadratic terms cancel, so each strip has linear area.
                def area(d):
                    return (.02 - 2*d)*(.03 - 2*d) - (.008 + 2*d)*(.018 + 2*d)

                expected = area(0) * (DEPTH - 2*BEVEL)
                for (d1, z1), (d2, z2) in zip(steps, steps[1:]):
                    expected += (area(d1) + area(d2)) * (z2 - z1)
                self.assertAlmostEqual(self.assert_solid(mesh), expected, places=14)

    def test_fillet_normals_follow_the_arc_and_split_at_outline_corners(self):
        spec = preset('fillet')
        mesh = extrude_rings([OUTER], DEPTH, spec)
        normals = {}
        for face, corners in zip(mesh['faces'], mesh['corner_normals']):
            for index, normal in zip(face, corners):
                point = rounded(mesh['positions'][index])
                normals.setdefault(point, set()).add(rounded(normal))
        for inward, axial in bevel_steps(spec):
            for sign, z in ((1, DEPTH - BEVEL + axial), (-1, BEVEL - axial)):
                side, end = inward / BEVEL - 1, sign * axial / BEVEL
                self.assertEqual(normals[rounded((inward, inward, z))],
                                 {rounded((side, 0, end)), rounded((0, side, end))})

    def test_step_ledges_keep_flat_normals_and_sharp_risers(self):
        mesh = extrude_rings([OUTER], DEPTH, preset('step'))
        for normal, corners in zip(mesh['normals'], mesh['corner_normals']):
            self.assertEqual(list(corners), [normal] * 3)
            self.assertEqual(sum(abs(v) > 1e-12 for v in normal), 1)

    def test_concave_step_ledge_uses_the_other_diagonal_on_both_rims(self):
        for segments in (1, 4):
            with self.subTest(segments=segments):
                mesh = extrude_rings([ACUTE], DEPTH, preset('step', segments))
                self.assert_solid(mesh)

    def test_step_ledge_retries_a_zero_area_split(self):
        # The first corner and both ends of the first inset edge are collinear.
        triangle = [(0, 0), (.006, 0), (0, .006)]
        inset = [(.001, .001), (.002, .002), (.001, .003)]
        with patch('typography_3d._offset_ring', return_value=inset):
            mesh = extrude_rings([triangle], DEPTH, preset('step', 1))
        self.assert_solid(mesh)

    def test_step_rejects_a_fold_when_neither_diagonal_works(self):
        # At seven eighths of the inset the first edge has already turned
        # past the clamped corner's direction of travel.
        with self.assertRaisesRegex(ValueError, 'ledge'):
            extrude_rings([ACUTE], DEPTH, preset('step', 8))

    def test_zero_depth_and_repeated_samples_do_not_duplicate_faces(self):
        straight = extrude_rings([OUTER], DEPTH)
        for profile in ('fillet', 'step'):
            with self.subTest(profile=profile):
                self.assertEqual(extrude_rings([OUTER], DEPTH, preset(profile, depth=0)), straight)
                spec = preset(profile)
                expected = extrude_rings([OUTER], DEPTH, spec)
                repeated = [point for point in bevel_steps(spec) for _ in range(2)]
                with patch('typography_3d.bevel_steps', return_value=repeated):
                    self.assertEqual(extrude_rings([OUTER], DEPTH, spec), expected)

    def test_collapsing_stroke_is_rejected(self):
        for profile in ('fillet', 'step'):
            for height in (.03, .0015):
                narrow = [(0, 0), (.0015, 0), (.0015, height), (0, height)]
                with self.subTest(profile=profile, height=height), self.assertRaises(ValueError):
                    extrude_rings([narrow], DEPTH, preset(profile, segments=1))

    def test_counter_cannot_cross_the_outer_wall(self):
        narrow = [(.0015, .006), (.014, .006), (.014, .024), (.0015, .024)]
        for profile in ('fillet', 'step'):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                extrude_rings([OUTER, narrow], DEPTH, preset(profile))

    def test_clamped_miter_keeps_outward_normals(self):
        acute = [(0, 0), (.02, 0), (.001, .004)]
        for profile in ('fillet', 'step'):
            with self.subTest(profile=profile):
                spec = preset(profile, depth=.0002)
                mesh = extrude_rings([acute], DEPTH, spec)
                self.assert_solid(mesh)
                for x, y, _ in mesh['positions']:
                    distance = min(math.dist((x, y), point) for point in acute)
                    self.assertLessEqual(distance, spec['miter_limit'] * spec['bevel_depth_m'] + 1e-12)

    def test_invalid_bevel_cannot_fall_back_to_chamfer(self):
        for spec in (preset('other'), preset('step', depth=-BEVEL),
                     preset('fillet', depth=DEPTH / 2), dict(preset('step'), miter_limit=3)):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                extrude_rings([OUTER], DEPTH, spec)

    def test_segment_limit_precedes_sampling(self):
        with patch('typography_3d.bevel_steps', side_effect=AssertionError):
            for count in (0, True, 1.5, LIMITS['bevel_segments'] + 1, 10**12):
                with self.subTest(count=count), self.assertRaises(ValueError):
                    extrude_rings([OUTER], DEPTH, preset('step', count))

    def test_mesh_budgets_include_both_ends_walls_and_caps_before_offsetting(self):
        # Four steps give nine rings per end, plus two cap triangles per end.
        for limit, maximum in (('MAX_VERTICES', 72), ('MAX_TRIANGLES', 140)):
            with self.subTest(limit=limit), patch('typography_3d.' + limit, maximum - 1):
                with patch('typography_3d._offset_ring', side_effect=AssertionError):
                    with self.assertRaises(ValueError):
                        extrude_rings([OUTER], DEPTH, preset('step'))


if __name__ == '__main__':
    unittest.main()
