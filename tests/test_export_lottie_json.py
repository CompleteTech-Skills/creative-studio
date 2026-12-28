"""Static Lottie conversion of validated 2D records."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from vector_rig2d_contracts import validate_contract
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

    def test_large_fitted_stroke_width_modes(self):
        rig, profile = fixtures()
        rig['view_box'] = [0, 0, 1, 1]
        profile.update(width=8192, height=8192)
        body, head = rig['bones']
        path = rig['paths'][2]
        rig['paths'] = [path]
        points = [[0, 262144], [1, 262144]]
        vertices = [dict(point=p, handle_in=p, handle_out=p, mode='corner') for p in points]
        path['outline'] = [dict(closed=False, vertices=vertices)]
        path['stroke'].update(width=524288, cap='butt')
        head.update(pivot=[0, 0], matrix=[1, 0, 0, 1, 0, 0])
        validate_contract(profile)
        scale = 1 + 2**-30
        # Scaling the fixed half-width would move the top edge by two pixels.
        for mode, sx in (('fixed', scale), ('uniform', 1)):
            with self.subTest(mode=mode):
                body.update(pivot=[0, 0], matrix=[sx, 0, 0, scale, 0, 0])
                path['stroke']['width_mode'] = mode
                validate_contract(rig)
                with self.assertRaisesRegex(ValueError, mode.capitalize() + ' stroke'):
                    export_lottie(rig, profile)

    def test_fixed_stroke_uses_exact_combined_scale(self):
        rig, profile = fixtures()
        rig['paths'] = [rig['paths'][2]]
        body, head = rig['bones']
        for parent, child in ((2, .5), (1 + 2**-30, 1 - 2**-30)):
            body.update(pivot=[0, 0], matrix=[parent, 0, 0, parent, 0, 0])
            head.update(pivot=[0, 0], matrix=[child, 0, 0, child, 0, 0])
            validate_contract(rig)
            if parent == 2:
                export_lottie(rig, profile)
            else:
                # The product rounds to one in floating point.
                with self.assertRaisesRegex(ValueError, 'Fixed stroke'):
                    export_lottie(rig, profile)

    def test_pivot_rounding_amplified_by_ancestors(self):
        rig, profile = fixtures()
        rig['paths'] = [rig['paths'][1]]
        rig['paths'][0]['stroke'] = None
        body, head = rig['bones']
        body.update(pivot=[0, 0], matrix=[1e6, 0, 0, 1e6, 0, 0])
        zoom = dict(body, id='zoom', parent='body', svg_id=None)
        joint = dict(body, id='joint', parent='zoom', svg_id=None,
                     pivot=[1e6, 0], matrix=[1, 0, 0, 1, 4e-11, 0])
        head.update(parent='joint', pivot=[0, 0], matrix=[1e-12, 0, 0, 1e-12, 0, 0])
        rig['bones'] = [body, zoom, joint, head]
        # Losing the joint offset moves the face center from x=140 to x=100.
        with self.assertRaisesRegex(ValueError, 'translation'):
            export_lottie(rig, profile)

    def test_root_pivot_rounding_amplified_by_fit(self):
        rig, profile = fixtures()
        rig['view_box'] = [0, 0, 2e-10, 2.4e-10]
        rig['bones'][0].update(pivot=[0, 1e6], matrix=[1, 0, 0, 1, 0, 4e-11])
        with self.assertRaisesRegex(ValueError, 'translation'):
            export_lottie(rig, profile)

    def test_large_view_box_origin_preserves_centering(self):
        rig, profile = fixtures()
        rig['view_box'] = [1e6, 0, 2e-10, 4.8e-10]
        rig['paths'] = [rig['paths'][1]]
        head = rig['bones'][1]
        rig['bones'] = [head]
        head.update(parent=None, pivot=[0, 0], matrix=[2e-12, 0, 0, 2e-12, 1e6, 0])
        position = export_lottie(rig, profile)['layers'][0]['ks']['p']['k']
        self.assertAlmostEqual(position[0], 50)

    def test_fitted_scales_with_subnormal_determinant(self):
        rig, profile = fixtures()
        rig['view_box'] = [0, 0, 4e-160, 4.8e-160]
        rig['paths'] = [rig['paths'][1]]
        head = rig['bones'][1]
        rig['bones'] = [head]
        for sign in (1, -1):
            with self.subTest(sign=sign):
                head.update(parent=None, pivot=[0, 0], matrix=[2e-162, 0, 0, sign*2e-162, 0, 0])
                scale = export_lottie(rig, profile)['layers'][0]['ks']['s']['k']
                self.assertAlmostEqual(scale[0], 100)
                self.assertAlmostEqual(scale[1], sign*100)

    def test_zero_pivot_world_precision(self):
        rig, profile = fixtures()
        body, head = rig['bones']
        body.update(pivot=[0, 0], matrix=[1e6, 0, 0, 1, 0, 0])
        zoom = dict(body, id='zoom', parent='body', svg_id=None)
        joint = dict(zoom, id='joint', parent='zoom', matrix=[1e5, 0, 0, 1, 0, 0])
        head.update(parent='joint', pivot=[0, 0], matrix=[1e-17, 1, -1, 1e-17, 0, 0])
        rig['bones'] = [body, zoom, joint, head]
        path = rig['paths'][1]
        rig['paths'] = [path]
        path['stroke'] = None
        points = [[80, 0], [120, 0], [120, 4e-16], [80, 4e-16]]
        vertices = [dict(point=p, handle_in=p, handle_out=p, mode='corner') for p in points]
        path['outline'] = [dict(closed=True, vertices=vertices)]
        # The near-quarter turn maps (100, 0) to (100, 100) before rounding.
        validate_contract(rig)
        with self.assertRaisesRegex(ValueError, 'precision'):
            export_lottie(rig, profile)

        # The binary cosine of pi/2 would reproduce the input exactly,
        # hiding a 61-pixel difference at (100, 0) from the encoded 90°.
        joint['matrix'][0] = 1e4
        residue = 6.123233995736766e-17
        head['matrix'] = [residue, 1, -1, residue, 0, 0]
        validate_contract(rig)
        with self.assertRaisesRegex(ValueError, 'precision'):
            export_lottie(rig, profile)

        for a, b in ((0, 1), (0, -1), (-1, 0)):
            with self.subTest(a=a, b=b):
                head['matrix'] = [a, b, -b, a, 0, 0]
                export_lottie(rig, profile)

        # The binary sine and cosine also round on opposite sides of
        # sqrt(1/2). A float round trip through 45° hides both errors.
        a, b = 0.7071067811865476, 0.7071067811865475
        head['matrix'] = [a, b, -b, a, 0, 0]
        validate_contract(rig)
        with self.assertRaisesRegex(ValueError, 'precision'):
            export_lottie(rig, profile)
        head['pivot'] = [1, 0]
        validate_contract(rig)
        with self.assertRaisesRegex(ValueError, 'Bone translation'):
            export_lottie(rig, profile)
        joint['matrix'][0] = 1e-6
        export_lottie(rig, profile)

        head['pivot'] = [0, 0]
        joint['matrix'][0] = 1e5
        head['matrix'] = [1e-17, 1, -1, 1e-17, 0, 0]
        # Put the rotation on a parent with no artwork. Only the control
        # points reach far enough from the origin to reveal the error.
        rig['bones'].append(dict(zoom, id='leaf', parent='head', matrix=[1, 0, 0, 1, 0, 0]))
        path['bone'] = 'leaf'
        for point in points:
            point[0] *= 1e-8
        export_lottie(rig, profile)
        for handle in ('handle_in', 'handle_out'):
            with self.subTest(handle=handle):
                vertices[1][handle] = [100, 0]
                validate_contract(rig)
                with self.assertRaisesRegex(ValueError, 'precision'):
                    export_lottie(rig, profile)
                vertices[1][handle] = vertices[1]['point']

        # Rounding the parent scale to a percentage also changes how the
        # child translation cancels the parent's offset.
        head['matrix'] = [1.1, 0, 0, 1, -110, 0]
        rig['bones'][-1]['matrix'] = [1e-12, 0, 0, 1e-12, 100, 0]
        validate_contract(rig)
        with self.assertRaisesRegex(ValueError, 'precision'):
            export_lottie(rig, profile)

    def test_stroke_world_precision(self):
        rig, profile = fixtures()
        body, head = rig['bones']
        body.update(pivot=[0, 0], matrix=[2**19, 0, 0, 1, 0, 0])
        zoom = dict(body, id='zoom', parent='body', svg_id=None)
        joint = dict(zoom, id='joint', parent='zoom')
        head.update(parent='joint', pivot=[0, 0], matrix=[2**-54, 1, -1, 2**-54, 0, 0])
        rig['bones'] = [body, zoom, joint, head]
        path = rig['paths'][2]
        rig['paths'] = [path]
        stroke = path['stroke']
        stroke.update(width_mode='transform', miter_limit=4)

        # The centerline is accurate, but rounding to 90 degrees moves a
        # unit normal by 8 pixels after the ancestors scale X by 2**57.
        h = 2**-50
        for cap, join, width, points in (
            ('butt', 'round', 2, [[0, 0], [0, h]]),
            ('square', 'round', .0002, [[0, 0], [h, h]]),
            ('butt', 'miter', .0002, [[2*h, -h], [0, 0], [2*h, h]]),
            ('butt', 'round', .00016, [[.00008, 0], [.00008, h]]),
        ):
            with self.subTest(cap=cap, join=join, width=width):
                vertices = [dict(point=p, handle_in=p, handle_out=p, mode='corner') for p in points]
                path['outline'] = [dict(closed=False, vertices=vertices)]
                stroke.update(cap=cap, join=join, width=width)
                validate_contract(rig)
                with self.assertRaisesRegex(ValueError, 'precision'):
                    export_lottie(rig, profile)
                stroke['width'] = .00004
                export_lottie(rig, profile)

        # Rounding the incoming offset to (-100, -100) retracts the
        # second control onto the first. The start cap turns 45 degrees.
        rig['bones'] = [head]
        head.update(parent=None, matrix=[1, 0, 0, 1, 40, 40])
        stroke.update(cap='square', width=20)
        start = dict(point=[0, 0], handle_in=[0, 0], handle_out=[0, 0], mode='corner')
        end = dict(point=[100, 100], handle_in=[0, 1e-15], handle_out=[100, 100], mode='corner')
        path['outline'] = [dict(closed=False, vertices=[start, end])]
        validate_contract(rig)
        with self.assertRaisesRegex(ValueError, 'precision'):
            export_lottie(rig, profile)
        stroke['width'] = .00004
        export_lottie(rig, profile)

    def test_rounded_stroke_tangents(self):
        rig, profile = fixtures()
        path = rig['paths'][2]
        rig['paths'] = [path]
        stroke = path['stroke']
        stroke.update(width=20, cap='butt', join='bevel')
        origin = dict(point=[0, 0], handle_in=[0, 0], handle_out=[0, 0], mode='corner')
        far = dict(point=[100, 100], handle_in=[100, 100], handle_out=[0, 1e-15], mode='corner')
        other = dict(point=[0, 100], handle_in=[0, 100], handle_out=[0, 100], mode='corner')
        for closed, vertices in (
            (False, [far, origin]),           # End cap
            (False, [far, origin, other]),    # Interior join
            (True, [origin, other, far]),     # Closing segment
        ):
            with self.subTest(closed=closed, count=len(vertices)):
                path['outline'] = [dict(closed=closed, vertices=vertices)]
                validate_contract(rig)
                with self.assertRaisesRegex(ValueError, 'precision'):
                    export_lottie(rig, profile)

        # A fallback can also reverse direction or rotate without vanishing.
        path['outline'] = [dict(closed=False, vertices=[far, origin])]
        for control in ([-1e-15, -1e-15], [1e-15, 1e-14]):
            with self.subTest(control=control):
                far['handle_out'] = control
                validate_contract(rig)
                with self.assertRaisesRegex(ValueError, 'precision'):
                    export_lottie(rig, profile)
        # Collinear fallback and negligible rotation are both safe.
        far['handle_out'] = [1e-15, 1e-15]
        export_lottie(rig, profile)
        far['handle_out'] = [1, 1e-15]
        export_lottie(rig, profile)

        # A tiny rotation can switch a bevel to a miter at the cutoff.
        stroke.update(join='miter', miter_limit=4)
        path['outline'] = [dict(closed=False, vertices=[far, origin, other])]
        export_lottie(rig, profile)
        with self.subTest(join='miter cutoff'):
            stroke['miter_limit'] = 1.4142135623730951
            validate_contract(rig)
            with self.assertRaisesRegex(ValueError, 'precision'):
                export_lottie(rig, profile)

        # Both tips fit, but the acute join magnifies the same rotation.
        with self.subTest(join='acute miter'):
            point = [1, 3e-6]
            other.update(point=point, handle_in=point, handle_out=point)
            stroke['miter_limit'] = 1_000_000
            validate_contract(rig)
            with self.assertRaisesRegex(ValueError, 'precision'):
                export_lottie(rig, profile)

    def test_rounded_primary_handle_under_zoom(self):
        rig, profile = fixtures()
        path = rig['paths'][2]
        rig['paths'] = [path]
        for bone in rig['bones']:
            bone.update(pivot=[0, 0], matrix=[2**19, 0, 0, 2**19, 0, 0])
        start = dict(point=[100, 100], handle_in=[100, 100], handle_out=[0, 1e-15], mode='corner')
        end = dict(point=[0, 0], handle_in=[1, 1], handle_out=[0, 0], mode='corner')
        path['outline'] = [dict(closed=False, vertices=[start, end])]
        stroke = path['stroke']
        stroke.update(width_mode='transform', cap='butt', width=4096)
        # Both primary handles remain extended. The control moves less
        # than .0003 pixels, but the wide cap rotates by over .002 pixels.
        validate_contract(rig)
        with self.assertRaisesRegex(ValueError, 'precision'):
            export_lottie(rig, profile)
        stroke['width'] = 2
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
