import math
import json
import struct
import sys
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scene3d_terrain import Heightfield
from terrain_contours import extract_contours, render_svg, export_polyline_json, export_glb_lines


def decode_glb_lines(payload):
    """Decode GLB POSITION views independently of the exporter implementation."""
    magic, version, total = struct.unpack_from('<4sII', payload)
    if magic != b'glTF' or version != 2 or total != len(payload):
        raise AssertionError('invalid GLB header')
    json_size, json_type = struct.unpack_from('<I4s', payload, 12)
    if json_type != b'JSON':
        raise AssertionError('missing GLB JSON chunk')
    document = json.loads(payload[20:20 + json_size].decode('utf-8').rstrip(' \0'))
    bin_header = 20 + json_size
    bin_size, bin_type = struct.unpack_from('<I4s', payload, bin_header)
    if bin_type != b'BIN\0' or bin_header + 8 + bin_size != len(payload):
        raise AssertionError('invalid GLB BIN chunk')
    binary = payload[bin_header + 8:]
    decoded = []
    for mesh in document['meshes']:
        for primitive in mesh['primitives']:
            if primitive.get('mode') != 3:
                raise AssertionError('contour primitive is not LINE_STRIP')
            accessor = document['accessors'][primitive['attributes']['POSITION']]
            view = document['bufferViews'][accessor['bufferView']]
            if accessor['componentType'] != 5126 or accessor['type'] != 'VEC3':
                raise AssertionError('POSITION is not float VEC3')
            offset = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
            values = struct.unpack_from('<' + 'f' * accessor['count'] * 3, binary, offset)
            decoded.append([list(values[i:i + 3]) for i in range(0, len(values), 3)])
    return document, decoded


class TerrainContoursTest(unittest.TestCase):
    def test_repeated_rounded_levels_are_rejected(self):
        upper = math.nextafter(1.0, math.inf)
        for low, high in ((1.0, upper), (-upper, -1.0)):
            with self.subTest(low=low):
                terrain = Heightfield(width=2, depth=2, resolution=2, elevation=2,
                                      heights=[[low, low], [high, high]])
                with self.assertRaisesRegex(ValueError, 'strictly increasing'):
                    extract_contours(terrain, 2**-54, major_every=2)

    def test_rounded_level_bounds_and_budgets(self):
        terrain = Heightfield(width=2, depth=2, resolution=2, elevation=5,
                              heights=[[4.25, 4.25], [4.3, 4.3]])
        contours = extract_contours(terrain, .1)
        self.assertEqual(len(contours), 1)
        self.assertEqual(contours[0]['level'], 4.3)
        self.assertEqual(contours[0]['points'], [[-1, 4.3, 1], [1, 4.3, 1]])
        root = ET.fromstring(render_svg(terrain, contours))
        self.assertEqual(len(root.findall('.//{http://www.w3.org/2000/svg}path')), 1)
        with self.assertRaises(ValueError):
            extract_contours(terrain, .1, max_segments=1)
        two_levels = Heightfield(width=2, depth=2, resolution=2, elevation=5,
                                 heights=[[4.2, 4.2], [4.3, 4.3]])
        with self.assertRaises(ValueError):
            extract_contours(two_levels, .1, max_levels=1)

        negative = Heightfield(width=2, depth=2, resolution=2, elevation=5,
                               heights=[[-4.3, -4.3], [-4.25, -4.25]])
        with self.assertRaises(ValueError):
            extract_contours(negative, .1, max_segments=1)

        below = math.nextafter(4.3, -math.inf)
        terrain = Heightfield(width=2, depth=2, resolution=2, elevation=5,
                              heights=[[4.25, 4.25], [below, below]])
        self.assertEqual(extract_contours(terrain, .1), [])

    def test_saddle_endpoint_pairs(self):
        e = 2**-52
        negative = [('bottom', 'right'), ('left', 'top')]
        positive_or_tied = [('bottom', 'left'), ('right', 'top')]

        def side(point):
            x, _, z = point
            if abs(x) == 1:
                return 'left' if x < 0 else 'right'
            self.assertEqual(abs(z), 1)
            return 'top' if z < 0 else 'bottom'

        for level, heights, expected in (
            (0, [[1+e, -1], [-1, 1-e]], negative),
            (0, [[-1, 1+e], [1-e, -1]], positive_or_tied),
            (0, [[1, -1], [-1, 1]], positive_or_tied),
            # Subtracting the level can also erase a small offset.
            (1, [[2, -e/4], [0, 2]], negative),
        ):
            with self.subTest(heights=heights):
                terrain = Heightfield(width=2, depth=2, resolution=2, elevation=2,
                                      heights=heights)
                pairs = [tuple(sorted(map(side, c['points'])))
                         for c in extract_contours(terrain, 1) if c['level'] == level]
                self.assertCountEqual(pairs, expected)

    def test_svg_layer_elevations_round_trip(self):
        step = 2**-42
        terrain = Heightfield(width=2, depth=2, resolution=2, elevation=2,
                              heights=[[1, 1], [1+2*step, 1+2*step]])
        contours = extract_contours(terrain, step, major_every=2)
        root = ET.fromstring(render_svg(terrain, contours))
        for major, name in ((False, 'minor'), (True, 'major')):
            expected = [c['level'] for c in contours if c['major'] == major]
            self.assertEqual(len(expected), 1)
            group = root.find(f"{{*}}g[@id='{name}']")
            self.assertEqual([float(p.get('data-elevation')) for p in group], expected)

    def test_boundary_endpoints_are_sampleable(self):
        for along_x in (True, False):
            with self.subTest(along_x=along_x):
                heights = [[z if along_x else x for x in range(7)] for z in range(7)]
                width, depth = (12.8, 6) if along_x else (6, 12.8)
                terrain = Heightfield(width=width, depth=depth, resolution=7,
                                      elevation=6, heights=heights)
                line, = [c for c in extract_contours(terrain, 3) if c['level'] == 3]
                points = line['points']
                for sign, (x, y, z) in ((-1, points[0]), (1, points[-1])):
                    self.assertEqual(terrain.sample(x, z)['height'], y)
                    self.assertEqual(x if along_x else z, sign * 6.4)

    def test_rounded_corner_point_is_omitted(self):
        terrain = Heightfield(width=2, depth=2, resolution=2, elevation=10,
                              heights=[[1 + 2**-52, -10], [-10, -10]])
        contours = extract_contours(terrain, 1)
        with self.subTest(output='meters'):
            self.assertEqual([c['level'] for c in contours], list(range(-9, 1)))
        with self.subTest(output='svg'):
            root = ET.fromstring(render_svg(terrain, contours))
            self.assertIsNone(root.find(".//{*}path[@data-elevation='1']"))

    def test_collapsed_segment_keeps_its_neighbors_connected(self):
        heights = [[2 if x and z else -10 for x in range(4)] for z in range(4)]
        heights[1][1] = 1 + 2**-52
        terrain = Heightfield(width=6, depth=6, resolution=4, elevation=10,
                              heights=heights)
        line, = [c for c in extract_contours(terrain, 1) if c['level'] == 1]
        points = line['points']
        self.assertEqual(points.count([-1, 1, -1]), 1)
        self.assertEqual(points[0][2], 3)
        self.assertEqual(points[-1][0], 3)

    def test_crossing_just_off_even_grid_midpoint(self):
        terrain = Heightfield(width=2, depth=4, resolution=2, elevation=2,
                              heights=[[-1, 1 + 2**-52]] * 2)
        line, = extract_contours(terrain, 2)
        self.assertEqual(line['points'], [[-2**-53, 0, -2], [-2**-53, 0, 2]])

    def test_even_grid_corner_crossings_survive_extraction_and_svg(self):
        epsilon = 2**-52
        inner = math.nextafter(1.0, 0.0)
        for peak, base, interval in (
            (1 + epsilon, -4, 1),
            # The span rounds from 8 - epsilon to 8, putting the
            # approximate crossing exactly halfway between floats.
            (1 + 3*epsilon, -7 + 4*epsilon, 1 + 2*epsilon),
        ):
            for sign in (1, -1):
                # Mirror the corner and invert the heights to exercise both
                # edge directions at positive and negative levels.
                heights = [[base * sign] * 2 for _ in range(2)]
                corner = 0 if sign == 1 else 1
                heights[corner][corner] = sign * peak
                terrain = Heightfield(width=2, depth=2, resolution=2, elevation=7,
                                      heights=heights)
                level = sign * interval
                lines = [c for c in extract_contours(terrain, interval) if c['level'] == level]
                expected = [(-sign, -sign * inner), (-sign * inner, -sign)]
                with self.subTest(level=level, output='meters'):
                    self.assertEqual(len(lines), 1)
                    self.assertCountEqual([(x, z) for x, _, z in lines[0]['points']], expected)
                with self.subTest(level=level, output='svg'):
                    root = ET.fromstring(render_svg(terrain, lines))
                    paths = root.findall('.//{*}path')
                    self.assertEqual(len(paths), 1)
                    tokens = paths[0].get('d').split()
                    self.assertEqual(tokens[::3], ['M', 'L'])
                    self.assertCountEqual([(float(x), float(z))
                                           for x, z in zip(tokens[1::3], tokens[2::3])], expected)

    def test_tiny_centered_rings_survive_extraction_and_svg(self):
        epsilon = 2**-52
        for peak, size, interval, level, radius in (
            (1 + epsilon, 2, 1, 1, epsilon / 5),
            # Dividing by the height span first rounds the fraction to
            # zero or to a single subnormal unit, respectively.
            (2**-1073, 8, 5, 0, 2**-1073),
            (3 * 2**-1074, 8, 5, 0, 3 * 2**-1074),
        ):
            expected = {(-radius, 0), (radius, 0), (0, -radius), (0, radius)}
            for sign in (1, -1):
                heights = [[-4 * sign] * 3 for _ in range(3)]
                heights[1][1] = sign * peak
                terrain = Heightfield(width=size, depth=size, resolution=3, elevation=4,
                                      heights=heights)
                contours = extract_contours(terrain, interval)
                rings = [c for c in contours if c['level'] == sign * level]
                with self.subTest(peak=sign * peak, output='meters'):
                    self.assertEqual(len(rings), 1)
                    points = rings[0]['points']
                    self.assertEqual(len(points), 5)
                    self.assertEqual(points[0], points[-1])
                    self.assertEqual({(x, z) for x, _, z in points}, expected)
                with self.subTest(peak=sign * peak, output='svg'):
                    root = ET.fromstring(render_svg(terrain, rings))
                    paths = root.findall('.//{*}path')
                    self.assertEqual(len(paths), 1)
                    tokens = paths[0].get('d').split()
                    self.assertEqual(tokens[::3], ['M', 'L', 'L', 'L', 'Z'])
                    self.assertEqual({(float(x), float(z))
                                      for x, z in zip(tokens[1::3], tokens[2::3])}, expected)

    def test_svg_preserves_narrow_ridge_and_bounds(self):
        peak = 1 + 2**-42
        terrain = Heightfield(width=2, depth=peak, resolution=3, elevation=2,
                              heights=[[0, peak, 0]] * 3)
        contours = extract_contours(terrain, 1)
        root = ET.fromstring(render_svg(terrain, contours))
        xs = [float(p.get('d').split()[1]) for p in root.findall('.//{*}path')]
        self.assertEqual(xs, [c['points'][0][0] for c in contours])
        self.assertEqual(list(map(float, root.get('viewBox').split())), [-1, -peak / 2, 2, peak])

    def test_cone_rings_and_svg(self):
        n = 41
        heights = [[max(0, 8 - math.hypot(x - 20, z - 20) * .5)
                    for x in range(n)] for z in range(n)]
        terrain = Heightfield(width=20, depth=20, resolution=n, elevation=8, heights=heights)
        contours = extract_contours(terrain, 1, major_every=2)
        for level in range(1, 8):
            lines = [c for c in contours if c['level'] == level]
            self.assertEqual(len(lines), 1)
            points = lines[0]['points']
            self.assertEqual(points[0], points[-1])
            for x, y, z in points:
                self.assertEqual(y, level)
                self.assertLessEqual(abs(math.hypot(x, z) - (8-level)), .25)
            self.assertEqual(lines[0]['major'], level % 2 == 0)
        root = ET.fromstring(render_svg(terrain, contours))
        ns = {'s': 'http://www.w3.org/2000/svg'}
        layers = {g.get('id'): g for g in root.findall('s:g', ns)}
        self.assertEqual(set(layers), {'major', 'minor'})
        self.assertNotEqual(layers['major'].get('stroke-width'), layers['minor'].get('stroke-width'))
        self.assertTrue(layers['major'].findall('s:path', ns))
        self.assertTrue(layers['minor'].findall('s:path', ns))

    def test_plane_exact_vertices_and_boundaries(self):
        n = 5
        terrain = Heightfield(width=8, depth=4, resolution=n, elevation=8,
                              heights=[[x + z for x in range(n)] for z in range(n)])
        lines = [c for c in extract_contours(terrain, 2) if c['level'] == 4]
        self.assertEqual(len(lines), 1)
        points = lines[0]['points']
        self.assertEqual(len(points), len(set(map(tuple, points))))
        self.assertEqual(points[0][0], -4)
        self.assertEqual(points[-1][0], 4)
        self.assertTrue(all(abs(x / 2 + z + 4 - y) < 1e-10 for x, y, z in points))

    def test_saddle_is_deterministic_and_limits_are_enforced(self):
        terrain = Heightfield(width=2, depth=2, resolution=2, elevation=1,
                              heights=[[1, -1], [-1, 1]])
        a = extract_contours(terrain, .5)
        self.assertEqual(a, extract_contours(terrain, .5))
        self.assertEqual(len([c for c in a if c['level'] == 0]), 2)
        for interval in (0, -1, float('nan'), 1e-12):
            with self.assertRaises(ValueError):
                extract_contours(terrain, interval)
        with self.assertRaises(ValueError):
            extract_contours(terrain, .5, major_every=0)
        with self.assertRaises(ValueError):
            extract_contours(terrain, .5, max_segments=1)

    def test_contour_json_and_glb_match_on_non_square_terrain(self):
        n, width, depth = 41, 16, 8
        heights = [[2 - math.hypot((x - 20) * width / (n - 1),
                                   (z - 20) * depth / (n - 1)) * .5
                    for x in range(n)] for z in range(n)]
        terrain = Heightfield(width=width, depth=depth, resolution=n,
                              elevation=10, heights=heights)
        contours = extract_contours(terrain, 1, major_every=2)
        json_text = export_polyline_json(contours)
        self.assertEqual(json_text, export_polyline_json(contours))
        records = json.loads(json_text)['contours']
        self.assertEqual([(r['level'], r['major']) for r in records],
                         [(c['level'], c['major']) for c in contours])
        self.assertEqual([r['points'] for r in records], [c['points'] for c in contours])
        by_level = {level: [c for c in contours if c['level'] == level]
                    for level in (-1, 0, 1)}
        self.assertEqual([len(by_level[level]) for level in (-1, 0, 1)], [2, 1, 1])
        for level, lines in by_level.items():
            radius = (2 - level) / .5
            for line in lines:
                if level >= 0:
                    self.assertEqual(line['points'][0], line['points'][-1])
                else:
                    self.assertNotEqual(line['points'][0], line['points'][-1])
                    for x, _, z in (line['points'][0], line['points'][-1]):
                        self.assertTrue(abs(x) == width / 2 or abs(z) == depth / 2)
                for x, y, z in line['points']:
                    self.assertEqual(y, level)
                    self.assertLessEqual(abs(math.hypot(x, z) - radius), .21)
        glb = export_glb_lines(contours)
        self.assertEqual(glb, export_glb_lines(contours))
        gltf, decoded = decode_glb_lines(glb)
        self.assertEqual(len(decoded), len(contours))
        self.assertEqual(len(gltf['accessors']), len(contours))
        primitives = gltf['meshes'][0]['primitives']
        for actual, record, primitive in zip(decoded, records, primitives):
            self.assertEqual(primitive['extras'],
                             {'level': record['level'], 'major': record['major']})
            self.assertEqual(len(actual), len(record['points']))
            for got, expected in zip(actual, record['points']):
                for value, coordinate in zip(got, expected):
                    self.assertAlmostEqual(value, coordinate, places=5)

    def test_glb_accepts_decimal_contour_interval(self):
        terrain = Heightfield(width=4, depth=4, resolution=5, elevation=1,
                              heights=[[x * .05 for x in range(5)] for _ in range(5)])
        contours = extract_contours(terrain, .1)
        decimal_contours = [contour for contour in contours if contour['level'] == .1]
        self.assertEqual(len(decimal_contours), 1)
        gltf, decoded = decode_glb_lines(export_glb_lines(decimal_contours))
        self.assertEqual(gltf['meshes'][0]['primitives'][0]['extras']['level'], .1)
        self.assertEqual(len(decoded), 1)
        self.assertTrue(all(point[1] == struct.unpack('<f', struct.pack('<f', .1))[0]
                            for point in decoded[0]))

    def test_multiple_disconnected_closed_rings_remain_separate(self):
        n, width, depth = 33, 16, 8
        heights = []
        for z in range(n):
            row = []
            world_z = z * depth / (n - 1) - depth / 2
            for x in range(n):
                world_x = x * width / (n - 1) - width / 2
                peaks = [3 - .8 * math.hypot(world_x - center, world_z)
                         for center in (-4, 4)]
                row.append(max(-2, *peaks))
            heights.append(row)
        terrain = Heightfield(width=width, depth=depth, resolution=n,
                              elevation=4, heights=heights)
        rings = [line for line in extract_contours(terrain, 1)
                 if line['level'] == 0]
        self.assertEqual(len(rings), 2)
        for line in rings:
            self.assertEqual(line['points'][0], line['points'][-1])
        self.assertLess(max(point[0] for point in rings[0]['points']),
                        min(point[0] for point in rings[1]['points']))
        records = json.loads(export_polyline_json(rings))['contours']
        self.assertEqual([record['points'] for record in records],
                         [line['points'] for line in rings])
        gltf, decoded = decode_glb_lines(export_glb_lines(rings))
        self.assertEqual(len(gltf['meshes'][0]['primitives']), 2)
        self.assertEqual(len(decoded), 2)

    def test_contour_exports_empty_and_reject_nonfinite_data(self):
        terrain = Heightfield(width=8, depth=4, resolution=5, elevation=2,
                              heights=[[0] * 5 for _ in range(5)])
        self.assertEqual(extract_contours(terrain, 1), [])
        self.assertEqual(export_polyline_json([]), export_polyline_json([]))
        glb = export_glb_lines([])
        self.assertEqual(glb, export_glb_lines([]))
        header = struct.unpack_from('<4sII', glb)
        self.assertEqual(header, (b'glTF', 2, len(glb)))
        bad = [{'level': 0, 'major': False, 'points': [[0, float('nan'), 0], [1, 0, 0]]}]
        with self.assertRaises(ValueError):
            export_polyline_json(bad)
        with self.assertRaises(ValueError):
            export_glb_lines(bad)
        too_large = [{'level': 0, 'major': False,
                      'points': [[0, 0, 0], [3.5e38, 0, 0]]}]
        with self.assertRaisesRegex(ValueError, 'float32'):
            export_glb_lines(too_large)


if __name__ == '__main__':
    unittest.main()
