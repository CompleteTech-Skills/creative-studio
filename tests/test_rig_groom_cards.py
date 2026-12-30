import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import groom_cards
from rig_models import validate_geometry
from rig_gltf import export_geometry, read_gltf
from rig_interop import validate_gltf
from rig_mesh_precision import exact_cross


def guide(**changes):
    result = dict(spline='cubic', control_points=[[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0]],
                  width_profile=[0.2, 0.1], twist_rad=0.4, cross_section='ribbon', segments=12)
    result.update(changes)
    return result


class GroomCardsTests(unittest.TestCase):
    def check_rounded_bend(self, section, twist, yz, error):
        # At x=1 rounding erases the small offsets and the segments meet at
        # different fractions. At x=0 the same bend remains slightly skew.
        case = guide(cross_section=section, segments=1, twist_rad=twist,
                     width_profile=[.25, .25], control_points=[[1, y, z] for y, z in yz])
        with self.assertRaisesRegex(ValueError, error):
            groom_cards.generate_geometry(case)
        skew = dict(case, control_points=[[0, y, z] for y, z in yz])
        if section == 'ribbon':
            groom_cards.generate_geometry(skew)
        else:
            # The two skew edges miss each other, but a diagonal still
            # pierces a face. A thinner, more finely sampled tube is clear.
            with self.assertRaisesRegex(ValueError, 'triangle'):
                groom_cards.generate_geometry(skew)
            groom_cards.generate_geometry(dict(skew, segments=16, width_profile=[.01, .01]))

    def test_float32_ribbon_edge_crossing(self):
        for tip in (.25, .125):
            with self.subTest(tip=tip):
                case = guide(segments=1, twist_rad=math.pi - 1e-8, width_profile=[.25, tip],
                             control_points=[[1, i, 1] for i in range(4)])
                with self.assertRaisesRegex(ValueError, 'crossing'):
                    groom_cards.generate_geometry(case)
                groom_cards.generate_geometry(dict(case, segments=4))
        # At x=0 the small transverse offset survives float32 rounding.
        groom_cards.generate_geometry(guide(segments=1, twist_rad=math.pi - 1e-8,
                                            width_profile=[.25, .25]))

        bend = [(0, 0), (.5, 0), (1, .5), (1, 1)]
        self.check_rounded_bend('ribbon', math.pi - 1e-8, bend, 'crossing')
        # The untwisted edges are coplanar but do not intersect.
        groom_cards.generate_geometry(guide(segments=1, twist_rad=0, width_profile=[.25, .25],
                                            control_points=[[1, y, z] for y, z in bend]))

    def test_float32_adjacent_ribbon_overlap(self):
        # The return strip folds onto the first only when X rounds back to 4.
        for prefix, widths in (([], [.25, .25]), ([[4, 3, 4]], [.25, .25, .25, .125])):
            points = prefix + [[4, 4, 4], [4, 5, 4], [4.00000001, 4, 4]]
            case = guide(spline='catmull-rom', segments=len(points) - 1, twist_rad=0,
                         width_profile=widths, control_points=points)
            with self.subTest(widths=widths):
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    groom_cards.generate_geometry(case)
                case['control_points'][-1][0] = 4.000001
                groom_cards.generate_geometry(case)

    def test_float32_duplicate_ribbon_faces(self):
        # Only the smaller offset rounds rows 5 and 6 onto rows 0 and 1.
        def loop(offset):
            x = 4 + offset
            xy = [(4, 4), (4, 5), (4, 6), (5, 6), (5, x), (x, x), (x, 5)]
            return guide(spline='catmull-rom', segments=6, twist_rad=0,
                         width_profile=[.25, .25], control_points=[[a, b, 0] for a, b in xy])

        with self.assertRaisesRegex(ValueError, 'duplicate float32 triangle'):
            groom_cards.generate_geometry(loop(1e-8))
        groom_cards.generate_geometry(loop(1e-6))

    def test_float32_duplicate_ribbon_quad(self):
        # Reversing the row order switches diagonals, so no triangle repeats.
        def returning(x, twist=0):
            xy = [(4, 4), (4, 5), (4, 6), (6, 6), (6, 9), (x, 9), (x, 5), (x, 4)]
            return guide(spline='catmull-rom', segments=7, twist_rad=twist,
                         width_profile=[.25, .25], control_points=[[a, b, 4] for a, b in xy])

        with self.assertRaisesRegex(ValueError, 'duplicate float32 quad'):
            groom_cards.generate_geometry(returning(4.00000001))
        groom_cards.generate_geometry(returning(4.000001))

        # With a full turn the same corners are noncoplanar. The two
        # diagonals then give distinct surfaces.
        mesh = groom_cards.generate_geometry(returning(4, math.tau)).meshes[0]
        rows = mesh.positions.astype(np.float32).reshape(-1, 2, 3)
        np.testing.assert_array_equal(rows[:2], rows[-2:][::-1])

    def test_float32_split_return(self):
        # The midpoint at Y=4.5 splits the first strip's area across two
        # returning strips. Neither repeats its triangle or quad corners.
        def returning(x, section):
            xy = [(4, 4), (4, 5), (4, 6), (6, 6), (6, 9),
                  (x, 9), (x, 5), (x, 4.5), (x, 4)]
            return guide(spline='catmull-rom', cross_section=section, segments=8,
                         twist_rad=0, width_profile=[.25, .25],
                         control_points=[[a, b, 4] for a, b in xy])

        for section in ('ribbon', 'tube4', 'tube6'):
            with self.subTest(section=section):
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    groom_cards.generate_geometry(returning(4.00000001, section))
                groom_cards.generate_geometry(returning(4.000001, section))

    def test_coplanar_overlap_requires_area(self):
        # Two diamonds in the plane Z=X. Their boxes overlap even when the
        # diamonds share just a sloping edge or are slightly separated.
        diamond = np.array([[0, 0, 0], [2, 2, 2], [-2, 2, -2], [0, 4, 0]], dtype=float)
        faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6], [5, 7, 6]])

        def check(shift):
            groom_cards._check_duplicate_faces(np.vstack((diamond, diamond + shift)), faces)

        check([2, 2, 2])
        check([2, 2 + 2**-20, 2])
        check([2, 1, 2 + 2**-20])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            check([2, 2 - 2**-20, 2])

    def test_duplicate_ribbon_faces_in_different_vertex_order(self):
        # A half turn exchanges the ribbon edges on the return trip.
        # The last strip repeats the first with cyclically permuted corners.
        case = guide(spline='catmull-rom', segments=7, twist_rad=math.pi,
                     width_profile=[.25, .25],
                     control_points=[[4, 4, 4], [4, 5, 4], [4, 6, 4], [6, 6, 4],
                                     [6, 9, 4], [4, 9, 4], [4, 5, 4], [4, 4, 4]])
        with self.assertRaisesRegex(ValueError, 'duplicate float32 triangle'):
            groom_cards.generate_geometry(case)
        groom_cards.generate_geometry(dict(case, twist_rad=math.pi - .01))

    def test_float32_duplicate_tube_faces(self):
        # The guide returns with the same tangent but one side of twist,
        # so the repeated triangles have different columns and seam indices.
        for section, sides in (('tube4', 4), ('tube6', 6)):
            with self.subTest(section=section):
                case = guide(spline='catmull-rom', cross_section=section, segments=7,
                             twist_rad=7 / 6 * 2 * math.pi / sides, width_profile=[.25, .25],
                             control_points=[[4, 4, 4], [4, 5, 4], [4, 6, 4], [6, 6, 4],
                                             [6, 2, 4], [4, 2, 4], [4, 4, 4], [4, 5, 4]])
                with self.assertRaisesRegex(ValueError, 'duplicate float32 triangle'):
                    groom_cards.generate_geometry(case)
                for point in case['control_points'][-3:]:
                    point[0] += 1e-6
                groom_cards.generate_geometry(case)

    def test_adjacent_ribbon_triangle_crossing(self):
        # Twisting takes the return strip through the plane of the first.
        case = guide(spline='catmull-rom', segments=2, twist_rad=.2,
                     width_profile=[.25, .25],
                     control_points=[[4, 4, 4], [4, 5, 4], [4.01, 4, 4]])
        with self.assertRaisesRegex(ValueError, 'triangle'):
            groom_cards.generate_geometry(case)
        groom_cards.generate_geometry(dict(case, twist_rad=0))

    def test_adjacent_tube_triangle_crossing(self):
        # The two arms of this bend intersect only with the larger diameter.
        for section in ('tube4', 'tube6'):
            case = guide(spline='catmull-rom', cross_section=section, segments=2,
                         twist_rad=0, width_profile=[.625, .625],
                         control_points=[[4, 4, 4], [4.25, 5, 4], [4.5, 4, 4]])
            with self.subTest(section=section):
                with self.assertRaisesRegex(ValueError, 'triangle'):
                    groom_cards.generate_geometry(case)
                groom_cards.generate_geometry(dict(case, width_profile=[.25, .25]))

    def test_float32_twisted_ribbon_length(self):
        case = guide(segments=1, twist_rad=math.pi / 2, width_profile=[.25, .25],
                     control_points=[[0, 4096 + i * .00005, 0] for i in range(4)])
        with self.assertRaises(ValueError):
            groom_cards.generate_geometry(case)
        case['control_points'] = [[0, i * .00005, 0] for i in range(4)]
        groom_cards.generate_geometry(case)

    def test_float32_tube_diagonal_pinch(self):
        for tip in (.25, .125):
            with self.subTest(tip=tip):
                case = guide(cross_section='tube4', segments=1,
                             twist_rad=-math.pi / 2 + 1e-9, width_profile=[.25, tip],
                             control_points=[[1, i, 1] for i in range(4)])
                with self.assertRaisesRegex(ValueError, "pinched"):
                    groom_cards.generate_geometry(case)
                case['segments'] = 4
                groom_cards.generate_geometry(case)

        self.check_rounded_bend('tube4', -math.pi / 2 + 1e-9,
                                [(-1, 1), (-.5, 1), (0, 1.5), (0, 2)], 'pinched')

    def test_float32_tube_edge_crossing(self):
        self.check_rounded_bend('tube4', 1e-9,
                                [(0, 1), (1, 1), (2, 2.5), (2, 2)], 'crossing')

    def test_float32_tube_edge_diagonal_crossing(self):
        case = guide(cross_section='tube4', segments=1, twist_rad=-math.atan(.5),
                     width_profile=[2, math.sqrt(5)],
                     control_points=[[4, 4, 4], [4, 5, 4], [4, 6.25, 3.375], [4, 6.25, 3.875]])
        # Edge 2-7 and diagonal 1-5 meet at fractions 13/14 and 5/14.
        with self.assertRaisesRegex(ValueError, 'crossing'):
            groom_cards.generate_geometry(case)
        # Shift the tip ring one float32 step in Y while preserving its tangent.
        for point in case['control_points'][2:]:
            point[1] += 2**-21
        # The edges now miss, but diagonal 3-7 cuts triangle (0, 1, 5).
        with self.assertRaisesRegex(ValueError, 'triangle'):
            groom_cards.generate_geometry(case)
        groom_cards.generate_geometry(dict(case, segments=16, width_profile=[.01, .01]))

    def test_float32_perimeter_diagonal_crossing(self):
        def bend(y, reverse):
            points = [[4, 4, 4], [4, 4.5, 4], [3.25, y, 4], [3.25, y, 4.5]]
            return guide(cross_section='tube4', segments=1, twist_rad=0,
                         width_profile=[2, 2], control_points=points[::-1] if reverse else points)

        # Rounding puts vertex 7 in the root plane. Edge 1-2 and diagonal
        # 3-7 then meet at fractions 4/9 and 8/9. Reverse to test the tip.
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                with self.assertRaisesRegex(ValueError, 'crossing'):
                    groom_cards.generate_geometry(bend(5.00000001, reverse))
                # Just above the root plane, diagonal 3-7 pierces triangle
                # (1, 2, 6). In reverse, closing edge 3-0 pierces (1, 6, 5).
                case = bend(5.000001, reverse)
                with self.assertRaisesRegex(ValueError, 'triangle'):
                    groom_cards.generate_geometry(case)
                groom_cards.generate_geometry(dict(case, width_profile=[.5, .5]))

    def test_float32_tube6_triangle_crossing(self):
        # In the second strip the seam diagonal (7, 19) cuts (11, 12, 18).
        case = guide(spline='catmull-rom', cross_section='tube6', segments=2, twist_rad=0,
                     width_profile=[.25, 2, 2],
                     control_points=[[3.25, -4, 4.5], [4, 4, 4], [3.25, 4, 4.5]])
        with self.assertRaisesRegex(ValueError, 'triangle'):
            groom_cards.generate_geometry(case)
        # Move the tip farther along Y to clear the second ring.
        case['control_points'][-1][1] = 6
        groom_cards.generate_geometry(case)

    def test_segment_triangle_contact(self):
        face = ((0, 0, 0), (4, 0, 0), (0, 4, 0))
        hits = groom_cards._segment_hits_triangle
        # Endpoint contact and a segment entirely inside the triangle.
        self.assertTrue(hits((1, 1, 1), (1, 1, 0), *face))
        self.assertTrue(hits((1, 1, 0), (1, 2, 0), *face))
        # Both segments overlap the bounding box but miss the triangle.
        self.assertFalse(hits((2, 3, 0), (3, 2, 0), *face))
        self.assertFalse(hits((3, 3, -1), (3, 3, 1), *face))

    def test_float32_perimeter_longitudinal_crossing(self):
        # Closing edge 3-4 meets longitudinal edge 2-7.
        points = [[4, 4, 4], [4, 4.5, 4], [4.875, 5, 3.25], [4.875, 5, 3.75]]
        for controls in (points, points[::-1]):
            case = guide(cross_section='tube4', segments=1, twist_rad=0,
                         width_profile=[2, 2], control_points=controls)
            with self.subTest(controls=controls), self.assertRaisesRegex(ValueError, 'crossing'):
                groom_cards.generate_geometry(case)

    def test_float32_perimeter_crossing(self):
        for section, width in (('tube4', 3.25), ('tube6', 2.25)):
            with self.subTest(section=section):
                case = guide(cross_section=section, segments=1, twist_rad=0,
                             width_profile=[width, width],
                             control_points=[[4, 4, 4], [4, 4.5, 4],
                                             [4, 5.00000001, 4.5], [4, 5.00000001, 5]])
                with self.assertRaisesRegex(ValueError, 'crossing'):
                    groom_cards.generate_geometry(case)
                groom_cards.generate_geometry(dict(case, width_profile=[1.5, 1.5]))

    def test_float32_ribbon_width_crossing(self):
        # Only the larger lateral offset survives float32 rounding at x=4.
        for offset in (1e-7, 1e-6):
            x = 4 + offset
            case = guide(segments=1, twist_rad=math.pi, width_profile=[3.25, 3.25],
                         control_points=[[4, 4, 4], [4, 4.5, 4], [x, 5, 4.5], [x, 5, 5]])
            if offset == 1e-7:
                with self.assertRaisesRegex(ValueError, 'crossing'):
                    groom_cards.generate_geometry(case)
            else:
                groom_cards.generate_geometry(case)

    def test_float32_perimeter_crossing_at_seam(self):
        # The closing edge of the root meets the first edge of the tip.
        case = guide(cross_section='tube4', segments=1, twist_rad=0,
                     width_profile=[2.25, 2.25],
                     control_points=[[4, 4, 4], [4, 4.5, 4],
                                     [4.25, 5.00000001, 3.5], [4.25, 5.00000001, 3]])
        with self.assertRaisesRegex(ValueError, 'crossing'):
            groom_cards.generate_geometry(case)

    def test_float32_tube_length_collapse(self):
        for section in ('tube4', 'tube6'):
            for y in (0, 4096):
                with self.subTest(section=section, y=y):
                    case = guide(cross_section=section, segments=1, twist_rad=0,
                                 width_profile=[0.2, 0.1],
                                 control_points=[[0, y + i * .00005, 0] for i in range(4)])
                    if y:
                        with self.assertRaises(ValueError):
                            groom_cards.generate_geometry(case)
                    else:
                        groom_cards.generate_geometry(case)

    def test_ribbon_twist_sampling(self):
        for spline in ('cubic', 'catmull-rom'):
            for direction in (-1, 1):
                with self.subTest(spline=spline, direction=direction):
                    case = guide(spline=spline, segments=1, twist_rad=direction * math.tau,
                                 width_profile=[.25, .25],
                                 control_points=[[1, i, 0] for i in range(4)])
                    with self.assertRaisesRegex(ValueError, 'increase segments'):
                        groom_cards.generate_geometry(case)
                    coarse = dict(case, segments=2, twist_rad=1.5 * case['twist_rad'])
                    with self.assertRaisesRegex(ValueError, 'increase segments'):
                        groom_cards.generate_geometry(coarse)

                    geometry = groom_cards.generate_geometry(dict(case, segments=4))
                    # Around +Y, positive twist rotates the root width from -Z toward -X.
                    expected = .25 * np.array([[0, 0, -1], [-direction, 0, 0], [0, 0, 1],
                                               [direction, 0, 0], [0, 0, -1]])
                    for positions in (geometry.meshes[0].positions, self.check_export(geometry)):
                        rows = positions.reshape(-1, 2, 3)
                        np.testing.assert_allclose(rows[:, 1] - rows[:, 0], expected, atol=1e-12)

    def test_ribbon_twist_rounded_steps(self):
        for segments, below in ((5, True), (11, False)):
            points = [[0., 0., 0.]]
            for i in range(segments):
                angle = math.radians(i * 110)
                x, y, z = points[-1]
                points.append([x + 2 * math.cos(angle), y + 2 * math.sin(angle), z + .5])
            limit = math.pi * segments
            twist = math.nextafter(limit, 0) if below else limit
            for direction in (-1, 1):
                with self.subTest(segments=segments, direction=direction):
                    case = guide(spline='catmull-rom', control_points=points, segments=segments,
                                 width_profile=[.1, .1], twist_rad=direction * twist)
                    with self.assertRaisesRegex(ValueError, 'Ribbon twist exceeds half a turn'):
                        groom_cards.generate_geometry(case)
                    groom_cards.generate_geometry(dict(case, twist_rad=direction * limit * .5))

    def test_float32_ribbon_face_area_collapse(self):
        for transverse in (1e-15, 1e-30):
            with self.subTest(transverse=transverse):
                case = guide(segments=1, twist_rad=0, width_profile=[1., 1.],
                             control_points=[[4096. + i * .5e-4, i * transverse, i * 1e-14]
                                             for i in range(4)])
                with self.assertRaisesRegex(ValueError, 'degenerate geometry'):
                    groom_cards.generate_geometry(case)
                groom_cards.generate_geometry(dict(case, control_points=[
                    [i * .5e-4, i * transverse, i * 1e-14] for i in range(4)]))

    def test_tube_twist_sampling(self):
        for section, sides in (('tube4', 4), ('tube6', 6)):
            for direction in (-1, 1):
                with self.subTest(section=section, direction=direction):
                    case = guide(cross_section=section, segments=1,
                                 width_profile=[0.2, 0.2],
                                 twist_rad=direction * 2 * math.pi / sides)
                    with self.assertRaises(ValueError):
                        groom_cards.generate_geometry(case)
                    case['segments'] = 4
                    groom_cards.generate_geometry(case)

    def test_tube_twist_sampling_at_rounded_limit(self):
        for section, sides, segments in (('tube4', 4, 11), ('tube6', 6, 15691)):
            limit = segments * (math.tau / sides)
            for direction in (-1, 1):
                with self.subTest(section=section, direction=direction):
                    case = guide(cross_section=section, segments=segments,
                                 twist_rad=direction * limit, width_profile=[.2, .2])
                    # At the authored cutoff, reject before sampling a large guide.
                    with (mock.patch.object(groom_cards, '_sample',
                                            side_effect=AssertionError('Guide was sampled')),
                          self.assertRaisesRegex(ValueError, 'Tube twist requires more segments')):
                        groom_cards.generate_geometry(case)

    def test_tube_twist_sampling_checks_rounded_steps(self):
        for section, sides, segments in (('tube4', 4, 3), ('tube6', 6, 9)):
            # The authored total is below the cutoff, but one rounded step reaches it.
            limit = segments * (math.tau / sides)
            with self.subTest(section=section):
                case = guide(cross_section=section, segments=segments,
                             twist_rad=math.nextafter(limit, 0), width_profile=[.2, .2])
                with self.assertRaisesRegex(ValueError, 'Tube twist requires more segments'):
                    groom_cards.generate_geometry(case)
                groom_cards.generate_geometry(dict(case, twist_rad=limit * (1 - 1e-12)))

    def test_float32_tube_ring_collapse(self):
        for section in ('tube4', 'tube6'):
            for x in (0, 4096):
                with self.subTest(section=section, x=x):
                    case = guide(cross_section=section, segments=1, twist_rad=0,
                                 width_profile=[0.0001, 0.0001],
                                 control_points=[[x, y, 0] for y in range(4)])
                    if x:
                        with self.assertRaises(ValueError):
                            groom_cards.generate_geometry(case)
                    else:
                        groom_cards.generate_geometry(case)

    def check_normal_alignment(self, positions, triangles, normals):
        face_normals = np.array([exact_cross(face) for face in positions[triangles]], dtype=float)
        alignment = np.sum(face_normals * normals[triangles].mean(axis=1), axis=1)
        self.assertGreater(alignment.min(), 0)

    def check_export(self, geometry):
        mesh = geometry.meshes[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'hair.glb'
            export_geometry(geometry, path)
            doc = read_gltf(path)
            primitive = doc.json['meshes'][0]['primitives'][0]
            attrs = primitive['attributes']
            self.assertTrue({'POSITION', 'NORMAL', 'TEXCOORD_0'} <= set(attrs))
            positions = doc.accessor(attrs['POSITION']).astype(float)
            normals = doc.accessor(attrs['NORMAL']).astype(float)
            uv = doc.accessor(attrs['TEXCOORD_0'])
            triangles = doc.accessor(primitive['indices']).reshape(-1, 3)
            np.testing.assert_array_equal(triangles, mesh.triangles)
            np.testing.assert_allclose(positions, mesh.positions, atol=1e-6)
            np.testing.assert_allclose(normals, mesh.attributes['NORMAL'], atol=1e-6)
            np.testing.assert_allclose(uv, mesh.attributes['TEXCOORD_0'], atol=1e-6)
            self.check_normal_alignment(positions, triangles, normals)
            validator = Path(os.environ.get('HATCH_GLTF_VALIDATOR_ROOT', ROOT / 'tools/rig/node_modules/gltf-validator'))
            if shutil.which('node') and validator.exists():
                self.assertTrue(validate_gltf(path)['ok'])
            return positions

    def test_steep_twisted_taper_normals(self):
        cases = (([1, 2**56], [.025, .05, .1]),
                 ([2**56, 2**56, 1], [.025, .05, .1]),
                 ([1, 2**50], [.0025, .005, .01]))
        for widths, heights in cases:
            segments = len(widths) - 1
            with self.subTest(widths=widths, tip=heights[-1]):
                case = guide(segments=segments, twist_rad=segments * math.pi / 4,
                             width_profile=widths,
                             control_points=[[0, y, 0] for y in (0, *heights)])
                geometry = groom_cards.generate_geometry(case)
                mesh = geometry.meshes[0]
                self.check_normal_alignment(mesh.positions, mesh.triangles, mesh.attributes['NORMAL'])
                self.check_export(geometry)

    def test_width_profile_rows(self):
        large = 2**56
        # Row 5/6 rounds above the corresponding linspace knot, while
        # row 3/10 rounds below it. Check both sides of a large width step.
        rising = [1] * 6 + [large]
        falling = [large] * 3 + [1] * 8
        for profile, expected in ((rising, rising), (falling, falling),
                                  ([large, 1], [large, 1]),
                                  (rising, [1] * 11 + [large / 2, large]),
                                  ([1, 4, 1], [1, 2, 3, 4, 3, 2, 1])):
            case = guide(segments=len(expected) - 1, twist_rad=0, width_profile=profile)
            with self.subTest(profile=profile, segments=case['segments']):
                geometry = groom_cards.generate_geometry(case)
                np.testing.assert_array_equal(geometry.meshes[0].attributes['NORMAL'][:, 0], 1)
                for positions in (geometry.meshes[0].positions, self.check_export(geometry)):
                    widths = np.linalg.norm(positions[::2] - positions[1::2], axis=1)
                    np.testing.assert_array_equal(widths, expected)

    def test_spline_interior_rows(self):
        large = 2**56
        # Large terms cancel at both half and one third of the sampled span.
        cases = [('cubic', [large, 1, -.5, -large], 2, 1, .1875),
                 ('catmull-rom', [large, large/2, -large/2, -large + 8], 6, 3, -.5),
                 ('cubic', [large, 1, -.5, -8*large], 3, 1, 1/3),
                 ('catmull-rom', [large, large/4, -large/2, -5*large/4 + 16], 9, 4, -16/27)]
        for spline, heights, segments, row, expected in cases:
            case = guide(spline=spline, control_points=[[0, y, 0] for y in heights],
                         segments=segments, twist_rad=0, width_profile=[.25, .25])
            with self.subTest(spline=spline, row=row, segments=segments):
                geometry = groom_cards.generate_geometry(case)
                exported = self.check_export(geometry)
                for positions, height in ((geometry.meshes[0].positions, expected),
                                          (exported, float(np.float32(expected)))):
                    np.testing.assert_array_equal(positions.reshape(-1, 2, 3)[row, :, 1], height)

    def test_spline_interior_tangents(self):
        points = np.array([[0, y, 0] for y in (2**56, 1, 0, 2**56)], dtype=float)
        for spline, expected in (('cubic', -.75), ('catmull-rom', -11/8)):
            with self.subTest(spline=spline):
                _, derivative = groom_cards._sample(points, spline, 1, 2)
                np.testing.assert_array_equal(derivative, [0, expected, 0])

    def test_catmull_rom_control_rows(self):
        large = 2**56
        # The expanded polynomial can lose the tip coordinate or the
        # tangent of a short final span. Also, (15 / 22) * 22 rounds below 15.
        interior = [(15 - i) * large for i in range(23)]
        interior[15] = 1
        for heights in ([large, 1], [large, 2, 1], interior):
            controls = [[0, y, 0] for y in heights]
            case = guide(spline='catmull-rom', control_points=controls,
                         segments=len(controls) - 1, twist_rad=0, width_profile=[.25, .25])
            with self.subTest(segments=case['segments']):
                geometry = groom_cards.generate_geometry(case)
                exported = self.check_export(geometry)
                for positions in (geometry.meshes[0].positions, exported):
                    centers = positions.reshape(-1, 2, 3).mean(axis=1)
                    np.testing.assert_array_equal(centers, controls)

    def test_float32_normal_alignment(self):
        def ribbon(offset, degrees, tip=.12):
            return guide(segments=1, width_profile=[1, tip], twist_rad=math.radians(degrees),
                         control_points=[[offset, y, offset] for y in (0, 10, 20, 30)])

        # The rounded tip turns the second face away from its shading normal.
        # The same twist is safe at the origin or with finer sampling.
        self.check_export(groom_cards.generate_geometry(ribbon(0, 123)))
        distant = ribbon(1_000_000, 123)
        self.check_export(groom_cards.generate_geometry(dict(distant, segments=4)))
        with self.subTest(rounding='positions'):
            with self.assertRaisesRegex(ValueError, 'inconsistent'):
                groom_cards.generate_geometry(distant)
        # Here the rounded face still agrees with the native vertex normals.
        # Rounding the normals too takes the alignment just below zero.
        with self.subTest(rounding='normals'):
            with self.assertRaisesRegex(ValueError, 'inconsistent'):
                groom_cards.generate_geometry(ribbon(0, 145.659962, tip=.5))

    def test_geometry_and_export(self):
        cases = [guide(), guide(spline='catmull-rom', control_points=[[0, 0, 0], [0.1, 1, 0], [1, 2, .2], [1, 3, 1]]),
                 guide(control_points=[[0, 0, 0], [.001, 1, 0], [.002, 2, .001], [.003, 3, 0]])]
        for case in cases:
            for section in ('ribbon', 'tube4', 'tube6'):
                with self.subTest(spline=case['spline'], section=section):
                    case['cross_section'] = section
                    geometry = groom_cards.generate_geometry(case)
                    validate_geometry(geometry)
                    mesh = geometry.meshes[0]
                    normals, uv = mesh.attributes['NORMAL'], mesh.attributes['TEXCOORD_0']
                    self.assertTrue(np.isfinite(mesh.positions).all())
                    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-6)
                    self.assertEqual(uv[:, 1].min(), 0)
                    self.assertEqual(uv[:, 1].max(), 1)
                    tris = mesh.positions[mesh.triangles]
                    face = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0])
                    self.assertTrue(np.all(np.linalg.norm(face, axis=1) > 1e-12))
                    self.assertTrue(np.all(np.sum(face * normals[mesh.triangles].mean(axis=1), axis=1) > 0))
                    if section != 'ribbon':
                        stride = int(section[-1]) + 1
                        np.testing.assert_allclose(mesh.positions[::stride], mesh.positions[stride-1::stride], atol=1e-12)
                        np.testing.assert_allclose(normals[::stride], normals[stride-1::stride], atol=1e-12)
                        self.assertTrue(np.all(uv[::stride, 0] == 0))
                        self.assertTrue(np.all(uv[stride-1::stride, 0] == 1))
                    again = groom_cards.generate_geometry(case).meshes[0]
                    np.testing.assert_array_equal(mesh.positions, again.positions)
                    self.check_export(geometry)

    def test_bad_input(self):
        for changes in (dict(width_profile=[0, 1]), dict(width_profile=[-1, 1]),
                        dict(width_profile=[math.nan, 1]), dict(segments=0), dict(segments=10000000),
                        dict(control_points=[[0, 0, 0]] * 4),
                        dict(control_points=[[0, 0, 0], [0, 0, 0], [0, 1, 0], [0, 2, 0]]),
                        dict(twist_rad=math.inf), dict(cross_section='tube5')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                groom_cards.generate_geometry(guide(**changes))

    def test_twist_width_and_curve_affect_output(self):
        a = groom_cards.generate_geometry(guide(twist_rad=0)).meshes[0].positions
        b = groom_cards.generate_geometry(guide(twist_rad=1)).meshes[0].positions
        self.assertFalse(np.allclose(a[-2:], b[-2:]))
        self.assertAlmostEqual(np.linalg.norm(a[0]-a[1]), .2)
        self.assertAlmostEqual(np.linalg.norm(a[-2]-a[-1]), .1)
        curved = groom_cards.generate_geometry(guide(control_points=[[0, 0, 0], [1, 1, 0], [1, 2, 0], [0, 3, 0]])).meshes[0].positions
        self.assertGreater(curved[:, 0].max(), .5)
