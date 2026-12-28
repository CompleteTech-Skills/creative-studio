"""Static Lottie conversion of validated 2D records."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_lottie_json import export_lottie, validate_lottie

ROOT = Path(__file__).resolve().parents[1]


def fixtures():
    rig = json.loads((ROOT / 'examples/vector-rig2d/mascot.rig.json').read_text())
    profile = json.loads((ROOT / 'examples/vector-rig2d/sticker.profile.json').read_text())
    rig['bones'] = rig['bones'][:2]
    rig['bones'][0]['matrix'] = [1, 0, 0, 1, 10, 20]
    rig['bones'][1]['matrix'] = [1, 0, 0, 1, 3, 4]
    rig['paths'] = rig['paths'][:3]
    rig['shape_keys'] = []
    profile['layer_mapping'] = {'mode': 'per-bone', 'names': [{'rig_id': 'head', 'layer_name': 'Head'}]}
    profile['width'], profile['height'] = 200, 240
    # A second contour of the first shape, exercising compound fill rules.
    hole = copy.deepcopy(rig['paths'][0]['outline'][0])
    hole['vertices'].reverse()
    rig['paths'][0]['outline'].append(hole)
    rig['paths'][0]['fill']['rule'] = 'evenodd'
    return rig, profile


class LottieTests(unittest.TestCase):
    def test_static_geometry_and_determinism(self):
        rig, profile = fixtures()
        doc = export_lottie(rig, profile)
        validate_lottie(doc)
        self.assertEqual(json.dumps(doc, allow_nan=False), json.dumps(export_lottie(rig, profile), allow_nan=False))
        self.assertEqual((doc['v'].split('.')[0], doc['fr'], doc['w'], doc['h']), ('5', 30, 200, 240))
        layers = {layer['nm']: layer for layer in doc['layers']}
        body, head = layers['body'], layers['Head']
        self.assertEqual(doc['layers'][0]['nm'], 'Head')
        self.assertEqual([shape['nm'] for shape in head['shapes']], ['mouth', 'face'])
        self.assertEqual(head['parent'], body['ind'])
        self.assertEqual(body['ks']['a']['k'], [100, 200])
        self.assertEqual(body['ks']['p']['k'], [110, 220])
        self.assertEqual(head['ks']['p']['k'], [103, 104])
        group = body['shapes'][0]['it']
        paths = [item['ks']['k'] for item in group if item['ty'] == 'sh']
        self.assertEqual(len(paths), 2)
        self.assertTrue(paths[0]['c'])
        self.assertEqual(paths[0]['v'][0], [100, 95])
        self.assertAlmostEqual(paths[0]['i'][0][0], -24.853)
        self.assertAlmostEqual(paths[0]['o'][0][0], 24.853)
        fill = next(item for item in group if item['ty'] == 'fl')
        self.assertEqual((fill['r'], fill['o']['k']), (2, 100))
        groups = {shape['nm']: shape['it'] for shape in head['shapes']}
        self.assertEqual([item['ty'] for item in groups['face']], ['sh', 'st', 'fl', 'tr'])
        mouth = groups['mouth']
        self.assertFalse(next(item for item in mouth if item['ty'] == 'sh')['ks']['k']['c'])
        stroke = next(item for item in mouth if item['ty'] == 'st')
        self.assertEqual((stroke['lc'], stroke['lj'], stroke['w']['k']), (2, 2, 3))

    def test_view_box_fit_and_opacity(self):
        rig, profile = fixtures()
        rig['view_box'] = [10, 20, 200, 240]
        profile['width'], profile['height'] = 500, 480
        rig['paths'][0]['fill']['opacity'] = .4
        rig['paths'][2]['stroke']['opacity'] = .25
        layers = {layer['nm']: layer for layer in export_lottie(rig, profile)['layers']}
        self.assertEqual(layers['body']['ks']['p']['k'], [250, 400])
        self.assertEqual(layers['body']['ks']['s']['k'], [200, 200])
        fill = next(item for item in layers['body']['shapes'][0]['it'] if item['ty'] == 'fl')
        stroke = next(item for item in layers['Head']['shapes'][0]['it'] if item['ty'] == 'st')
        self.assertEqual((fill['o']['k'], stroke['o']['k']), (40, 25))

    def test_reject_unsupported(self):
        rig, profile = fixtures()
        for mutate in (
            lambda r, p: p['layer_mapping'].update(mode='per-path'),
            lambda r, p: r['omitted_features'].append({'feature': 'filter', 'svg_id': None}),
            lambda r, p: r['bones'][0].update(matrix=[1, 0, .5, 1, 0, 0]),
            lambda r, p: r['paths'].append(copy.deepcopy(r['paths'][0])),
            lambda r, p: r['bones'][0].update(matrix=[2, 0, 0, 2, 0, 0]),
        ):
            r, p = copy.deepcopy(rig), copy.deepcopy(profile)
            mutate(r, p)
            with self.assertRaises(ValueError):
                export_lottie(r, p)

    def test_structural_rejections(self):
        rig, profile = fixtures()
        doc = export_lottie(rig, profile)
        cases = []
        bad = copy.deepcopy(doc); del bad['fr']; cases.append(bad)
        bad = copy.deepcopy(doc); bad['layers'][0]['parent'] = 999; cases.append(bad)
        bad = copy.deepcopy(doc); bad['layers'][0]['parent'] = bad['layers'][1]['ind']; bad['layers'][1]['parent'] = bad['layers'][0]['ind']; cases.append(bad)
        bad = copy.deepcopy(doc); bad['layers'][0]['ks']['p']['k'][0] = float('nan'); cases.append(bad)
        for bad in cases:
            with self.assertRaises(ValueError):
                validate_lottie(bad)

    def test_duplicate_resolved_layer_names(self):
        rig, profile = fixtures()
        profile['layer_mapping']['names'][0]['layer_name'] = 'body'
        with self.assertRaisesRegex(ValueError, 'layer name'):
            export_lottie(rig, profile)

    def test_whole_pixel_dimensions_and_fractional_frame_rate(self):
        rig, profile = fixtures()
        doc = export_lottie(rig, profile)
        doc['fr'] = 29.97
        validate_lottie(doc)
        for key in ('w', 'h'):
            with self.subTest(key=key):
                bad = copy.deepcopy(doc)
                bad[key] = 200.5
                with self.assertRaises(ValueError):
                    validate_lottie(bad)
        doc['w'] = 200.0
        validate_lottie(doc)

    def test_tiny_nonuniform_stroke_transform(self):
        rig, profile = fixtures()
        rig['bones'][0]['matrix'] = [1e-13, 0, 0, 9e-13, 0, 0]
        for path in rig['paths']:
            if path['stroke']:
                path['stroke']['width_mode'] = 'uniform'
        with self.assertRaisesRegex(ValueError, 'Uniform stroke'):
            export_lottie(rig, profile)

    def test_tiny_fixed_stroke_scale(self):
        rig, profile = fixtures()
        rig['view_box'] = [0, 0, 1_000_000, 1_000_000]
        profile['width'], profile['height'] = 1, 1
        # At this fit, a relative scale error of 5e-7 differs by only 5e-13.
        rig['bones'][0]['matrix'] = [1.0000005, 0, 0, 1.0000005, 0, 0]
        with self.assertRaisesRegex(ValueError, 'Fixed stroke'):
            export_lottie(rig, profile)

    def test_small_shear_amplified_by_parent(self):
        rig, profile = fixtures()
        rig['paths'] = [rig['paths'][1]]
        rig['paths'][0]['stroke'] = None
        rig['bones'][0].update(pivot=[0, 0], matrix=[1000000, 0, 0, .01, 0, 0])
        rig['bones'][1].update(pivot=[0, 0], matrix=[.000001, 0, .00000009, 100, 0, 0])
        with self.assertRaisesRegex(ValueError, 'Sheared'):
            export_lottie(rig, profile)


if __name__ == '__main__':
    unittest.main()
