"""Layered SVG proposals retain exact flattened source pixels."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys
import subprocess
import tempfile
import traceback
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from character_decomposition import load_decomposition, recompose, validate_decomposition
from vector_svg import load_svg, rasterize
from vector_svg_decomp import _component_name, _identifier, convert_svg


class SvgDecompositionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_svg(self, body):
        path = self.root / 'art.svg'
        path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 20 20">' + body + '</svg>')
        return path

    def test_transformed_overlap_and_fractional_edge(self):
        source = self.write_svg('<g id="body"><rect x="2" y="2" width="12" height="12" fill="red"/></g>'
                                '<g id="head" transform="translate(3 2)" style="transform-origin: 4px 4px">'
                                '<circle cx="7" cy="7" r="5" fill="blue"/></g>')
        target = self.root / 'package'
        result = convert_svg(source, target)
        flat = rasterize(load_svg(source))
        self.assertTrue(any(0 < p < 255 for p in flat.getchannel('A').tobytes()))
        self.assertEqual(recompose(target).tobytes(), flat.tobytes())
        self.assertTrue(validate_decomposition(target, write=False)['ok'])
        self.assertEqual(len(result['components']), 2)
        by_name = {c['name']: c for c in result['components']}
        self.assertEqual(by_name['head']['pivot'], [7, 6])
        self.assertEqual(by_name['body']['pivot'], [8, 8])
        self.assertLess(by_name['body']['z_index'], by_name['head']['z_index'])
        self.assertTrue(all(c['review']['status'] == 'pending' for c in result['components']))
        self.assertEqual(load_decomposition(target)['extensions']['vector_svg']['sha256'], hashlib.sha256(source.read_bytes()).hexdigest())
        cli = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / 'scripts/hatch.py'),
                              'decompose-validate', '--run-dir', str(target)], capture_output=True, text=True)
        self.assertEqual(cli.returncode, 0, cli.stderr)

    def test_full_clip_preserves_half_alpha_rounding_and_layer_masks(self):
        source = self.root / 'pixel.svg'

        def render_mask(body, name, alpha):
            source.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1">'
                              '<defs><clipPath id="c"><rect width="1" height="1"/></clipPath></defs>'
                              f'{body}</svg>')
            self.assertEqual(rasterize(load_svg(source)).getpixel((0, 0)), (255, 0, 0, alpha))
            target = self.root / name
            result = convert_svg(source, target)
            with Image.open(target / result['components'][0]['mask']['path']) as mask:
                self.assertEqual(mask.getbbox(), (0, 0, 1, 1))
                return mask.tobytes()

        for width, paint, alpha in (('.03125', 'fill="#ff000010"', 1),
                                    ('1', 'fill="#ff00000a" fill-opacity="50%" opacity="70%"', 4),
                                    ('1', 'fill="red" opacity=".3"', 77)):
            with self.subTest(width=width, paint=paint):
                rect = f'<rect width="{width}" height="1" {paint}'
                plain = render_mask(rect + '/>', f'plain-{alpha}', alpha)
                clipped = render_mask(rect + ' clip-path="url(#c)"/>', f'clipped-{alpha}', alpha)
                self.assertEqual(plain, clipped)

        # Both forms give (1 * .04 + 69 * .09) * .16 / 2 = .5.
        for attribute in ('opacity', 'fill-opacity'):
            with self.subTest(attribute=attribute):
                body = (f'<g clip-path="url(#c)" {attribute}="16%">'
                        '<rect width=".5" height="1" fill="#ff000001" opacity="4%"/>'
                        '<rect x=".5" width=".5" height="1" fill="#ff000045" opacity="9%"/>'
                        '</g>')
                self.assertEqual(render_mask(body, attribute, 1), bytes([255]))

    def test_faint_clip_survives_group_fade_with_or_without_a_sibling(self):
        source = self.root / 'pixel.svg'
        for name, sibling in (('alone', ''), ('sibling', '<g/>')):
            with self.subTest(name=name):
                source.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1">'
                                  '<defs><clipPath id="c"><rect width=".6875" height="1"/></clipPath></defs>'
                                  '<g opacity="40%"><rect width="1" height="1" fill="#ff000002" '
                                  f'clip-path="url(#c)"/>{sibling}</g></svg>')
                # 2 * .6875 * .4 = .55, which rounds to one alpha unit.
                self.assertEqual(rasterize(load_svg(source)).getpixel((0, 0)), (255, 0, 0, 1))
                target = self.root / name
                result = convert_svg(source, target)
                with Image.open(target / result['components'][0]['mask']['path']) as mask:
                    self.assertEqual(mask.getpixel((0, 0)), 255)

    def test_faint_clipped_siblings_keep_layer_mask_at_full_root_opacity(self):
        source = self.root / 'pixel.svg'
        for opacity in ('.9', '1'):
            with self.subTest(opacity=opacity):
                source.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1" opacity="{opacity}">'
                                  '<defs><clipPath id="c"><rect width="1" height="1"/></clipPath></defs>'
                                  '<g fill="#ff000001">'
                                  '<rect width=".375" height="1" clip-path="url(#c)"/>'
                                  '<rect x=".375" width=".375" height="1" clip-path="url(#c)"/>'
                                  '</g></svg>')
                # Each span alone rounds to zero. Together they cover .75 of one alpha unit.
                self.assertEqual(rasterize(load_svg(source)).getpixel((0, 0)), (255, 0, 0, 1))
                target = self.root / f'opacity-{opacity}'
                result = convert_svg(source, target)
                with Image.open(target / result['components'][0]['mask']['path']) as mask:
                    self.assertEqual(mask.getpixel((0, 0)), 255)

    def test_unclipped_layer_keeps_faint_pixel_in_mixed_document(self):
        source = self.root / 'mixed.svg'
        source.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="2" height="1">'
                          '<defs><clipPath id="right"><rect x="1" width="1" height="1"/>'
                          '</clipPath></defs>'
                          '<g id="faint" fill="#ff000001"><rect width=".375" height="1"/>'
                          '<rect x=".375" width=".375" height="1"/></g>'
                          '<rect id="clipped" width="2" height="1" clip-path="url(#right)"/>'
                          '</svg>')
        flattened = rasterize(load_svg(source))
        self.assertEqual(flattened.getpixel((0, 0)), (255, 0, 0, 1))
        target = self.root / 'mixed'
        result = convert_svg(source, target)
        masks = {component['id']: component['mask']['path'] for component in result['components']}
        for layer, bounds in [('faint', (0, 0, 1, 1)), ('clipped', (1, 0, 2, 1))]:
            with Image.open(target / masks[layer]) as mask:
                self.assertEqual(mask.getbbox(), bounds)
        self.assertEqual(recompose(target).tobytes(), flattened.tobytes())

    def test_clipped_layers_keep_explicit_origin_and_use_clipped_bounds_for_default(self):
        source = self.write_svg('<defs><clipPath id="window"><rect x="2" y="1" width="4" height="4"/>'
                                '</clipPath></defs>'
                                '<g id="left" transform="translate(3 2)" transform-origin="0 0" '
                                'clip-path="url(#window)"><rect width="10" height="10"/></g>'
                                '<rect id="right" transform="translate(11 2)" width="10" height="10" '
                                'clip-path="url(#window)"/>')
        target = self.root / 'clipped'
        result = convert_svg(source, target)
        layers = {c['id']: c for c in result['components']}
        self.assertEqual(layers['left']['pivot'], [3, 2])
        self.assertEqual(layers['right']['pivot'], [15, 5])
        for name, bounds in [('left', (5, 3, 9, 7)), ('right', (13, 3, 17, 7))]:
            with Image.open(target / layers[name]['mask']['path']) as mask:
                self.assertEqual(mask.getbbox(), bounds)

    def test_explicit_zero_origin_and_omitted_origin_give_different_pivots(self):
        cases = [
            ('transform-origin="0 0"', [3, 2]),
            ('transform-origin="0px 0px"', [3, 2]),
            ('transform-origin="center" style="-webkit-transform-origin: 0 0"', [3, 2]),
            ('', [5, 4]),
        ]
        for index, (attributes, expected) in enumerate(cases):
            with self.subTest(attributes=attributes):
                source = self.write_svg(f'<rect width="4" height="4" transform="translate(3 2)" {attributes}/>')
                result = convert_svg(source, self.root / f'origin-{index}')
                self.assertEqual(result['components'][0]['pivot'], expected)

    def test_viewbox_hidden_layer_and_colliding_names(self):
        source = self.root / 'offset.svg'
        source.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20" viewBox="10 20 20 10">'
                          '<g id="A_B" style="transform-origin: 12px 22px" transform="translate(1 0)">'
                          '<rect x="11" y="21" width="3" height="3"/></g>'
                          '<rect id="hidden" display="none" width="4" height="4"/>'
                          '<rect id="a-b" x="25" y="21" width="3" height="3"/></svg>')
        first = convert_svg(source, self.root / 'one')
        second = convert_svg(source, self.root / 'two')
        self.assertEqual([c['id'] for c in first['components']], [c['id'] for c in second['components']])
        self.assertEqual(len(set(c['id'] for c in first['components'])), 2)
        self.assertEqual(first['components'][0]['pivot'], [6, 4])
        self.assertEqual(recompose(self.root / 'one').tobytes(), rasterize(load_svg(source)).tobytes())

    def test_occluded_layer_error_omits_private_id(self):
        private_id = 'private-client-42'
        source = self.write_svg('<rect display="none" width="4" height="4"/>'
                                '<rect x="15" width="3" height="3"/>'
                                f'<rect id="{private_id}" width="10" height="10"/>'
                                '<rect id="front" width="10" height="10"/>')
        target = self.root / 'covered'
        with self.assertRaises(ValueError) as error:
            convert_svg(source, target)
        self.assertNotIn(private_id, ''.join(traceback.format_exception(error.exception)))
        self.assertEqual(str(error.exception), 'SVG visible layer 2 has no visible pixels')
        self.assertFalse(target.exists())

    def test_refuses_unsupported(self):
        source = self.write_svg('<text x="0" y="10">hello</text>')
        with self.assertRaises(ValueError):
            convert_svg(source, self.root / 'bad')
        self.assertFalse((self.root / 'bad').exists())

    def test_root_opacity_does_not_erase_front_ownership(self):
        source = self.root / 'faded.svg'
        source.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" opacity="0.1">'
                          '<g id="back"><rect width="2" height="2"/><rect x="5" y="5" width="2" height="2" fill-opacity="0.016"/></g>'
                          '<g id="front"><rect x="8" y="8" width="2" height="2"/><rect x="5" y="5" width="2" height="2" fill-opacity="0.016"/></g></svg>')
        target = self.root / 'faded'
        result = convert_svg(source, target)
        self.assertEqual(len(result['components']), 2)
        by_id = {c['id']: c for c in result['components']}
        with Image.open(target / by_id['front']['mask']['path']) as mask:
            self.assertEqual(mask.getpixel((5, 5)), 255)
        with Image.open(target / by_id['back']['mask']['path']) as mask:
            self.assertEqual(mask.getpixel((5, 5)), 0)
        self.assertEqual(recompose(target).tobytes(), rasterize(load_svg(source)).tobytes())

    def test_near_opaque_root_fades_flattened_pixels_only(self):
        source = self.root / 'near-opaque.svg'
        for opacity in ('0.99999999999999999', '99.999999999999995%'):
            for extra_front_pixel in (False, True):
                with self.subTest(opacity=opacity, extra_front_pixel=extra_front_pixel):
                    extra = '<rect x="2" width="1" height="1"/>' if extra_front_pixel else ''
                    source.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="4" height="1" '
                                      f'opacity="{opacity}">'
                                      '<defs><clipPath id="c"><rect width="4" height="1"/></clipPath></defs>'
                                      '<g id="back" clip-path="url(#c)">'
                                      '<rect width="1" height="1" fill="#ff000001" opacity=".5"/>'
                                      '<rect x="1" width="1" height="1"/>'
                                      '<rect x="3" width="1" height="1" fill="#ff000001" opacity=".5"/>'
                                      '</g><g id="front">'
                                      '<rect width="1" height="1" fill="#0000ff01" opacity=".5"/>'
                                      f'{extra}</g></svg>')
                    # The fade erases the isolated half-alpha unit, but the two overlapping paints survive.
                    flattened = rasterize(load_svg(source))
                    extra_alpha = 255 if extra_front_pixel else 0
                    self.assertEqual(flattened.getchannel('A').tobytes(), bytes([1, 255, extra_alpha, 0]))
                    target = self.root / f'{opacity}-{extra_front_pixel}'
                    result = convert_svg(source, target)
                    masks = {c['id']: c['mask']['path'] for c in result['components']}
                    self.assertEqual(set(masks), {'back', 'front'})
                    with Image.open(target / masks['back']) as mask:
                        self.assertEqual(mask.tobytes(), bytes([0, 255, 0, 0]))
                    with Image.open(target / masks['front']) as mask:
                        self.assertEqual(mask.tobytes(), bytes([255, 0, extra_alpha, 0]))
                    self.assertEqual(recompose(target).tobytes(), flattened.tobytes())

    def test_identifier_collision_with_existing_hash_suffix(self):
        ids = ['a-b', 'a-b-648fa9b31bc7ff7e', 'a_b']
        source = self.write_svg(''.join(
            f'<rect id="{value}" x="{5 * index}" width="3" height="3"/>'
            for index, value in enumerate(ids)))
        for target in ('first', 'second'):
            result = convert_svg(source, self.root / target)
            self.assertEqual([c['id'] for c in result['components']], ids[:2] + [ids[1] + '-1'])

    def test_long_identifier_retries_fit_slug_limit(self):
        slug = 'a' * 75
        layer_id = slug + '_extra'
        hashed = slug + '-' + hashlib.sha256(layer_id.encode()).hexdigest()[:16]
        used = {slug, hashed}
        used.update(f'{hashed}-{i}' for i in range(1, 100))
        identifier = _identifier(layer_id, used)
        self.assertEqual(identifier, hashed + '-100')
        self.assertLessEqual(len(identifier), 96)

    def test_empty_layer_error_omits_private_id(self):
        private_id = 'private/artwork/draft.svg'
        source = self.write_svg('<rect width="3" height="3"/>'
                                f'<g id="{private_id}"/>')
        with self.assertRaises(ValueError) as error:
            convert_svg(source, self.root / 'empty')
        self.assertNotIn(private_id, str(error.exception))
        self.assertIn('layer 2 has no rendered pixels', str(error.exception))

    def test_reserved_identifier_and_prefixed_collision(self):
        for index, ids in enumerate([('AUX', 'layer-aux'), ('layer-aux', 'AUX')]):
            with self.subTest(ids=ids):
                source = self.write_svg(f'<rect id="{ids[0]}" width="3" height="3"/>'
                                        f'<rect id="{ids[1]}" x="10" width="3" height="3"/>')
                result = convert_svg(source, self.root / f'case-{index}')
                self.assertTrue((self.root / f'case-{index}').is_dir())
                identifiers = [c['id'] for c in result['components']]
                self.assertEqual(len(set(identifiers)), 2)
                self.assertTrue(all(identifier.startswith('layer-aux') for identifier in identifiers))

    def test_invalid_labels_fall_back_to_svg_id(self):
        for index, label in enumerate(('   ', 'x' * 8193)):
            with self.subTest(label_length=len(label)):
                source = self.write_svg('<g xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
                                        f'id="head" inkscape:label="{label}">'
                                        '<rect width="5" height="5"/></g>')
                result = convert_svg(source, self.root / f'label-{index}')
                self.assertEqual(result['components'][0]['name'], 'head')

    def test_component_name_precedence_and_limits(self):
        cases = [
            ('  Head  ', 'svg-id', 'layer-id', '  Head  '),
            ('x' * 8192, 'svg-id', 'layer-id', 'x' * 8192),
            (' ', 'svg-id', 'layer-id', 'svg-id'),
            ('x' * 8193, ' ', 'layer-id', 'layer-id'),
            (None, ' ', '\t', 'component-slug'),
        ]
        for label, svg_id, layer_id, expected in cases:
            with self.subTest(expected=expected[:20]):
                layer = SimpleNamespace(label=label, svg_id=svg_id, id=layer_id)
                self.assertEqual(_component_name(layer, 'component-slug'), expected)


if __name__ == '__main__':
    unittest.main()
