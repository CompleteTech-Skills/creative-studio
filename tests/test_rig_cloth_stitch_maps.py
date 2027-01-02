import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cloth_pattern_contracts import validate_contract
from cloth_pattern_stitch_maps import bake_pattern
from cloth_pattern_uv import sample_weave


class StitchMapBakeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        source = json.loads((root / 'examples/cloth-pattern/tunic.json').read_text())
        left, right = copy.deepcopy(source['panels'][:2])
        left.update(id='left', material_slot='cloth',
                    contour_m=[[0, 0], [1, 0], [1, 1], [0, 1]],
                    cutouts=[{'id': 'hole', 'contour_m': [[.2, .2], [.4, .2], [.4, .4], [.2, .4]]}],
                    darts=[], grain_angle_deg=0, triangle_target_edge_m=.2)
        right.update(id='right', material_slot='cloth',
                     contour_m=[[1, 0], [2, 0], [2, 1], [1, 1]],
                     cutouts=[], darts=[], grain_angle_deg=90, triangle_target_edge_m=.2)
        cls.pattern = copy.deepcopy(source)
        cls.pattern.update(id='stitch-map-test', panels=[left, right], tacks=[], seam_pairs=[{
            'id': 'join', 'panel_a': 'left', 'edge_range_a': {'first_edge': 1, 'edge_count': 1},
            'panel_b': 'right', 'edge_range_b': {'first_edge': 3, 'edge_count': 1},
            'flip_direction': True, 'max_ease_fraction': 0,
        }])
        validate_contract(cls.pattern)

        # A compact atlas fixture with broad triangles. The left panel's triangle
        # covers its cutout in UV space; the baker must still leave the hole clear.
        coordinates = [(0, 0), (1, 0), (1, 1), (0, 1),
                       (1, 0), (2, 0), (2, 1), (1, 1)]
        uvs = [(.05, .1), (.45, .1), (.45, .9), (.05, .9),
               (.55, .1), (.95, .1), (.95, .9), (.55, .9)]
        cls.mesh = {
            'pattern_coordinates': coordinates,
            'texcoord_0': uvs,
            'panels': {
                'left': {'offset': 0, 'count': 4, 'triangles': [(0, 1, 2), (0, 2, 3)]},
                'right': {'offset': 4, 'count': 4, 'triangles': [(4, 5, 6), (4, 6, 7)]},
            },
        }

    def test_bake_masks_gap_and_cutout_and_is_deterministic(self):
        maps = bake_pattern(self.pattern, self.mesh, 'cotton_twill', (100, 50), (.012, .009), offset_mm=2)
        again = bake_pattern(self.pattern, self.mesh, 'cotton_twill', (100, 50), (.012, .009), offset_mm=2)
        self.assertEqual(set(maps), {'albedo', 'normal', 'roughness'})
        for name in maps:
            self.assertEqual(maps[name].mode, 'RGBA')
            self.assertEqual(maps[name].tobytes(), again[name].tobytes())

        # UV gap between the two atlas islands and the center of the left hole
        # stay transparent in every output map.
        for name, image in maps.items():
            self.assertEqual(image.getpixel((50, 25))[3], 0)
            self.assertEqual(image.getpixel((17, 32))[3], 0)
            self.assertEqual(image.getpixel((10, 25))[3], 255)
            self.assertEqual(image.getpixel((90, 25))[3], 255)

    def test_decoded_tangent_normals_are_normalized(self):
        image = bake_pattern(self.pattern, self.mesh, 'denim', (100, 50), (.012, .009))['normal']
        for x, y in ((10, 25), (30, 10), (70, 25), (90, 40)):
            rgba = image.getpixel((x, y))
            self.assertEqual(rgba[3], 255)
            normal = tuple(channel / 127.5 - 1 for channel in rgba[:3])
            magnitude = sum(component * component for component in normal) ** .5
            self.assertAlmostEqual(magnitude, 1, delta=.012)
            self.assertGreater(normal[2], .9)

    def test_reversed_seam_changes_texels_within_one_pixel_of_edge(self):
        maps = bake_pattern(self.pattern, self.mesh, 'cotton_twill', (400, 200), (.012, .009))
        unsewn = copy.deepcopy(self.pattern)
        unsewn['seam_pairs'] = []
        plain = bake_pattern(unsewn, self.mesh, 'cotton_twill', (400, 200), (.012, .009))
        # The joined edges are at x=1m: x=180 in the left island and x=220
        # in the right island. Stitch/crease pixels must remain on each panel
        # and reach the seam boundary within one raster pixel.
        for x in (179, 220):
            y = 100
            self.assertEqual(maps['albedo'].getpixel((x, y))[3], 255)
        self.assertNotEqual(maps['albedo'].getpixel((179, 100))[:3],
                            plain['albedo'].getpixel((179, 100))[:3])
        self.assertNotEqual(maps['albedo'].getpixel((220, 100))[:3],
                            plain['albedo'].getpixel((220, 100))[:3])
        # The atlas gap remains unpainted, so the reversed counterpart did not bleed.
        self.assertEqual(maps['albedo'].getpixel((200, 100))[3], 0)

    def test_weave_uses_each_panels_grain(self):
        image = bake_pattern(self.pattern, self.mesh, 'denim', (100, 50), (.012, .009))['albedo']
        # Pixel centers map to corresponding panel points at (.5125, .4875).
        expected_left = sample_weave('denim', (.5125, .4875), (.012, .009), 0)[0]
        expected_right = sample_weave('denim', (1.5125, .4875), (.012, .009), 90)[0]
        for point, expected in (((25, 25), expected_left), ((75, 25), expected_right)):
            actual = image.getpixel(point)
            for channel, value in zip(actual[:3], expected):
                self.assertAlmostEqual(channel / 255, value, delta=1 / 255)


if __name__ == '__main__':
    unittest.main()
