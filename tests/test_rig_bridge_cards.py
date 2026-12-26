"""2D decomposition to 3D card rig: geometry, joints, admission and publication.

The artwork is an authored synthetic fixture. Its approvals exercise the review gate
and are not acceptance of any character.
"""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import bridge_2d3d
from bridge_2d_to_3d_cards import cards_from_decomposition, fill_hidden_colors, layer_depths
from character_decomposition import create_decomposition, load_decomposition, recompose
from decomposition_fixtures import make_fixture
from decomposition_package import _inventory
from decomposition_review import apply_review, review_template
from rig_errors import RigError, sha256
from rig_gltf import read_gltf
from rig_jobs import create_run
from rig_math import axis_angle
from rig_skeleton import evaluate_fk, neutral_pose, rotate_bone
from rig_skinning import evaluate_deformation
from rig_validation import validate_rig

ARM = 'anatomical-left-arm'


def decompose(home, name, change=None, *, annotated=True):
    art = make_fixture(home / (name + '-art'), name)
    if change:
        document = json.loads(art.annotation.read_text(encoding='utf-8'))
        change({c['id']: c for c in document['components']})
        art.annotation.write_text(json.dumps(document), encoding='utf-8')
    root = home / name
    create_decomposition(art.source, root, annotations=art.annotation if annotated else None, fixture=True,
                         character_id='hero', pixel_art=name == 'pixel')
    return root


def review(root, rejected=()):
    receipt = review_template(root)
    receipt.update(author='Automated fixture reviewer', note='Synthetic fixture; no production art acceptance.')
    receipt['reviews'] = [dict(id=c['id'], status='rejected' if c['id'] in rejected else 'approved', inspected=True,
                               note='Authored fixture geometry.') for c in receipt['annotation']['components']]
    apply_review(root, receipt)


def read_cards(path):
    """Return {component: (corners, UVs, triangles, texture, material)} straight from the GLB."""
    document = read_gltf(path)
    cards = {}
    for node in document.json['nodes']:
        if 'mesh' not in node:
            continue
        primitive, = document.json['meshes'][node['mesh']]['primitives']
        material = document.json['materials'][primitive['material']]
        texture = document.json['textures'][material['pbrMetallicRoughness']['baseColorTexture']['index']]
        buffer, offset, length, _ = document.view(document.json['images'][texture['source']]['bufferView'])
        with Image.open(io.BytesIO(buffer[offset:offset + length])) as image:
            pixels = np.asarray(image.convert('RGBA'))
        joint, = document.json['skins'][node['skin']]['joints']
        cards[document.json['nodes'][joint]['name']] = (
            document.accessor(primitive['attributes']['POSITION']), document.accessor(primitive['attributes']['TEXCOORD_0']),
            document.accessor(primitive['indices']).reshape(-1, 3), pixels, material)
    return cards


def look_from_front(cards, report, size):
    """Draw the cards for a viewer on +Z, one sample at each source pixel center."""
    canvas = Image.new('RGBA', size)
    center, bottom = report['origin_px']
    x = (np.arange(size[0]) + .5 - center) * report['meters_per_pixel']
    y = (bottom - np.arange(size[1]) - .5) * report['meters_per_pixel']
    for corners, uvs, _, pixels, material in sorted(cards.values(), key=lambda card: card[0][0, 2]):
        # Solve u(x) and v(y) from the corners, so mirrored or swapped UVs show up in the picture.
        u = np.linalg.lstsq(np.c_[corners[:, :2], np.ones(4)], uvs, rcond=None)[0]
        grid = np.stack([*np.meshgrid(x, y), np.ones((size[1], size[0]))], axis=-1) @ u
        inside = np.all((grid > 0) & (grid < 1), axis=-1)
        texel = np.floor(np.clip(grid, 0, 1 - 1e-9) * [pixels.shape[1], pixels.shape[0]]).astype(int)
        layer = pixels[texel[..., 1], texel[..., 0]].copy()
        if material['alphaMode'] == 'MASK':
            layer[..., 3] = np.where(layer[..., 3] >= material['alphaCutoff'] * 255, 255, 0)
        layer[~inside | (layer[..., 3] == 0)] = 0
        canvas.alpha_composite(Image.fromarray(layer))
    return np.asarray(canvas)


class CardRigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix='hatch-cards-')
        cls.addClassCleanup(directory.cleanup)
        cls.home = Path(directory.name).resolve()
        cls.approved = decompose(cls.home, 'cartoon')
        review(cls.approved)
        cls.draft = decompose(cls.home, 'alpha')

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='hatch-cards-out-')
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name).resolve()

    def convert(self, root=None, name='cards', **options):
        report = cards_from_decomposition(root or self.approved, self.out / name, **options)
        return report, self.out / name / report['glb']['path']

    def refuse(self, code, root=None, name='refused', **options):
        with self.assertRaises(RigError) as caught:
            cards_from_decomposition(root or self.approved, self.out / name, **options)
        self.assertEqual(caught.exception.report['code'], code)
        text = json.dumps(caught.exception.report)
        for private in (self.home, self.out):
            self.assertNotIn(private.name, text)
        return caught.exception.report

    def test_front_view_reproduces_the_artwork_with_exact_layers(self):
        pixel = decompose(self.home, 'pixel')
        for root, modes in ((self.approved, {'MASK'}), (self.draft, {'MASK', 'BLEND'}), (pixel, {'MASK'})):
            with self.subTest(root=root.name):
                manifest = load_decomposition(root)
                report, path = self.convert(root, root.name, layer_spacing=.02, scale_meters=1.5, allow_unreviewed=True)
                cards = read_cards(path)
                self.assertEqual(set(cards), {c['id'] for c in manifest['components']})
                for component in manifest['components']:
                    corners = cards[component['id']][0]
                    np.testing.assert_array_equal(corners[:, 2], np.full(4, component['z_index'] * .02, dtype=np.float32))
                order = [c['id'] for c in sorted(manifest['components'], key=lambda c: (c['z_index'], c['id']))]
                self.assertEqual([card['component'] for card in report['cards']], order)
                size = manifest['canvas']['width'], manifest['canvas']['height']
                np.testing.assert_array_equal(look_from_front(cards, report, size), np.asarray(recompose(root)))
                self.assertEqual({card[4]['alphaMode'] for card in cards.values()}, modes)
                points = np.concatenate([card[0] for card in cards.values()])
                np.testing.assert_allclose([points[:, 1].min(), points[:, 1].max()], [0, 1.5], atol=1e-6)
                self.assertAlmostEqual(points[:, 0].min(), -points[:, 0].max(), places=6)
                for corners, _, triangles, _, _ in cards.values():
                    a, b, c = np.moveaxis(corners[triangles], 1, 0)
                    self.assertTrue(np.all(np.cross(b - a, c - a)[:, 2] > 0), 'Cards must face +Z.')

    def test_turning_a_limb_pivots_its_card_around_the_2d_joint(self):
        report, path = self.convert()
        claims = read_gltf(path).json['asset']['extras']['hatchRig']
        self.assertEqual((claims['review_status'], claims['fixture']), ('pending', True))
        rig = create_run(path, self.out / 'run', identifier='hero')
        self.assertTrue(validate_rig(rig)['ok'])
        self.assertTrue(rig.manifest['source']['fixture'])
        self.assertEqual(rig.manifest['review']['status'], 'pending')
        cards = {card['component']: card for card in report['cards']}
        center, bottom = report['origin_px']
        rest = evaluate_deformation(rig)
        for bone in (ARM, 'head'):
            with self.subTest(bone=bone):
                angle = math.radians(35)
                pose = rotate_bone(rig.skeleton, neutral_pose(rig.skeleton), bone, axis_angle([0, 0, 1], angle))
                turned = evaluate_deformation(rig, pose)
                x, y = cards[bone]['pivot_px']
                joint = np.array([x - center, bottom - y]) * report['meters_per_pixel']
                rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
                moved = {bone} | {name for name, card in cards.items() if card['parent_bone'] == bone}
                self.assertEqual(len(moved), {ARM: 1, 'head': 7}[bone])
                for name, card in cards.items():
                    before, after = rest[card['mesh']]['positions'], turned[card['mesh']]['positions']
                    expected = before.copy()
                    if name in moved:
                        expected[:, :2] = (before[:, :2] - joint) @ rotation.T + joint
                    np.testing.assert_allclose(after, expected, atol=1e-6)

    def test_bones_sit_on_the_pivots_and_keep_the_hierarchy(self):
        report, path = self.convert()
        rig = create_run(path, self.out / 'run', identifier='hero')
        center, bottom = report['origin_px']
        world, bones = evaluate_fk(rig.skeleton), {b['id']: b for b in rig.skeleton['bones']}
        self.assertEqual(rig.skeleton['root'], 'cards.root')
        components = load_decomposition(self.approved)['components']
        self.assertEqual(len(bones), len(components) + 1)
        for component in components:
            bone, (x, y) = bones[component['id']], component['pivot']
            self.assertEqual(bone['parent'], component['parent_id'] or 'cards.root')
            np.testing.assert_allclose(bone['head'], [(x - center) * report['meters_per_pixel'],
                                                      (bottom - y) * report['meters_per_pixel'],
                                                      component['z_index'] * .01], atol=1e-9)
            np.testing.assert_array_equal(world[component['id']][:3, :3], np.eye(3))
            skin = rig.weights[component['id'] + '.card']
            self.assertEqual(skin.joints, [component['id']])
            np.testing.assert_array_equal(skin.weights, [[1, 0, 0, 0]] * 4)

    def test_missing_approval_needs_the_explicit_flag(self):
        self.assertEqual(self.refuse('BRIDGE_UNREVIEWED', self.draft)['observed'], 'pending')
        report, _ = self.convert(self.draft, allow_unreviewed=True)
        self.assertEqual(report['source']['review_status'], 'pending')
        self.assertIn('not fully approved', report['warnings'][0])
        self.assertEqual(self.convert(name='approved')[0]['warnings'], [])

    def test_a_rejected_component_is_refused_even_with_the_flag(self):
        root = decompose(self.home, 'accessories')
        review(root, rejected={'hat'})
        self.refuse('BRIDGE_REJECTED', root, allow_unreviewed=True)

    def test_changed_or_missing_sources_are_refused(self):
        for index, damage in enumerate((lambda root: next((root / 'components').rglob('*.png')).write_bytes(b'x'),
                                        lambda root: (root / 'original.png').unlink(),
                                        lambda root: (root / 'decomposition.json').write_text('{'),
                                        lambda root: (root / 'decomposition.json').unlink())):
            with self.subTest(damage=index):
                root = self.home / f'damaged-{index}'
                shutil.copytree(self.approved, root)
                damage(root)
                self.refuse('BRIDGE_DECOMPOSITION', root, allow_unreviewed=True)
        self.assertEqual(list(self.out.iterdir()), [])

    def test_shared_layers_stay_apart_in_drawing_order(self):
        def share(components):
            for name in ('mouth', 'eye-highlights', 'anatomical-right-eye', 'anatomical-left-eye'):
                components[name]['z_index'] = 9
        report, path = self.convert(decompose(self.home, 'overlap', share), allow_unreviewed=True)
        depths = {card['component']: card['z_m'] for card in report['cards']}
        self.assertEqual(depths['anatomical-left-eye'], 9 * .01)
        self.assertLess(depths['anatomical-left-eye'], depths['anatomical-right-eye'])
        self.assertLess(depths['anatomical-right-eye'], depths['eye-highlights'])
        self.assertLess(depths['eye-highlights'], depths['mouth'])
        self.assertLess(depths['mouth'], 10 * .01)
        self.assertEqual(len({card[0][0, 2] for card in read_cards(path).values()}), len(depths))

    def test_unassigned_pixels_go_just_behind_the_character(self):
        leftover = dict(id='unassigned', category='unassigned', z_index=-100000)
        arm, far = dict(id='arm', category='limb', z_index=-3), dict(id='far', category='limb', z_index=-100000)
        self.assertEqual(layer_depths([leftover, arm], .5), dict(unassigned=-2., arm=-1.5))
        self.assertEqual(layer_depths([leftover], .5), dict(unassigned=0.))
        self.assertEqual(layer_depths([far, arm], .5), dict(far=-50000., arm=-1.5))
        root = decompose(self.home, 'creature', annotated=False)
        report, _ = self.convert(root, allow_unreviewed=True)
        card, = report['cards']
        x0, y0, x1, y1 = card['bbox_px']
        self.assertEqual((card['z_m'], card['pivot_px'], card['pivot_source']), (0, [(x0 + x1) / 2, (y0 + y1) / 2], 'center'))
        self.assertEqual(len(report['warnings']), 3)

    def test_a_missing_pivot_uses_the_recorded_suggestion_and_says_so(self):
        home = self.out / 'source'
        home.mkdir()
        root = decompose(home, 'cartoon', lambda components: components['head'].update(pivot=None))
        report, _ = self.convert(root, allow_unreviewed=True)
        card = next(card for card in report['cards'] if card['component'] == 'head')
        self.assertEqual(card['pivot_source'], 'suggested')
        self.assertEqual(card['pivot_px'], load_decomposition(root)['rig']['suggested_pivots']['head']['point'])
        self.assertIn('is a guess: head.', ' '.join(report['warnings']))

    def test_layers_too_close_for_a_glb_are_refused(self):
        components = load_decomposition(self.approved)['components']
        with patch('bridge_2d_to_3d_cards.layer_depths',
                   return_value={c['id']: 1000 + i * 1e-6 for i, c in enumerate(components)}):
            self.refuse('BRIDGE_LAYER_SPACING')

    def test_hidden_colors_come_from_the_nearest_visible_pixel(self):
        pixels = np.zeros((3, 7, 4), dtype=np.uint8)
        pixels[0, 0], pixels[0, 6], pixels[2, 0] = (200, 10, 10, 255), (10, 200, 10, 90), (10, 10, 200, 255)
        result = fill_hidden_colors(pixels)
        np.testing.assert_array_equal(result[..., 3], pixels[..., 3])
        self.assertEqual(result[0, :, :3].tolist(), [[200, 10, 10]] * 4 + [[10, 200, 10]] * 3)
        self.assertEqual(result[1:, 6, :3].tolist(), [[10, 200, 10]] * 2)
        self.assertEqual(result[2, 3, :3].tolist(), [10, 10, 200])
        self.assertTrue(result[1, 3, :3].any())
        self.assertFalse(fill_hidden_colors(np.zeros((2, 3, 4), dtype=np.uint8)).any())
        # Decomposition stores hidden pixels as black; no card may keep them.
        for corners, uvs, triangles, texture, material in read_cards(self.convert()[1]).values():
            hidden = texture[..., 3] == 0
            colors = {tuple(color) for color in texture[~hidden][:, :3]}
            self.assertLessEqual({tuple(color) for color in texture[hidden][:, :3]}, colors)

    def test_filters_keep_pixel_art_sharp(self):
        home = self.out / 'source'
        home.mkdir()
        for name, filters in (('pixel', (9728, 9728)), ('alpha', (9729, 9987))):
            _, path = self.convert(decompose(home, name), name, allow_unreviewed=True)
            sampler, = read_gltf(path).json['samplers']
            self.assertEqual(sampler, dict(magFilter=filters[0], minFilter=filters[1], wrapS=33071, wrapT=33071))

    def test_every_run_gives_the_same_bytes_and_leaves_the_source_alone(self):
        before = _inventory(self.approved, exclude_receipt=False)
        first, path = self.convert(name='first')
        second, again = self.convert(name='second')
        self.assertEqual(first, second)
        self.assertEqual(path.read_bytes(), again.read_bytes())
        self.assertEqual(first['glb'], dict(path='hero.glb', sha256=sha256(path), bytes=path.stat().st_size))
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ['hero.glb'])
        self.assertEqual(_inventory(self.approved, exclude_receipt=False), before)

    def test_destinations_are_new_and_outside_the_source(self):
        (self.out / 'taken').mkdir()
        self.refuse('BRIDGE_DESTINATION', name='taken')
        self.refuse('BRIDGE_DESTINATION', name=self.approved / 'inside')
        self.assertEqual(list((self.out / 'taken').iterdir()), [])
        self.assertFalse((self.approved / 'inside').exists())
        for bad in ('bad\udcff', 'bad\0name'):
            self.refuse('BRIDGE_PATH', name=bad)
            self.refuse('BRIDGE_PATH', self.home / bad)

    def test_a_failed_write_publishes_nothing(self):
        with patch('atomic_publish._rename_no_replace', side_effect=OSError(28, 'No space left', str(self.out))):
            self.refuse('BRIDGE_OUTPUT')
        self.assertEqual(list(self.out.iterdir()), [])

    def test_options_outside_their_range_are_refused(self):
        for value in (0, -1, math.nan, math.inf, 1e9, True, '1', None):
            self.refuse('BRIDGE_OPTION', layer_spacing=value)
            self.refuse('BRIDGE_OPTION', scale_meters=value)

    def test_missing_packages_are_named_without_loading_the_source(self):
        with patch.dict(sys.modules, {'numpy': None}), patch('bridge_2d_to_3d_cards._load') as load:
            self.refuse('BRIDGE_DEPENDENCY')
        load.assert_not_called()

    def test_command_line_reports_json_and_exit_codes(self):
        def run(*arguments):
            output, errors = io.StringIO(), io.StringIO()
            with redirect_stdout(output), redirect_stderr(errors):
                code = bridge_2d3d.main(['cards-from-decomp', *map(str, arguments)])
            return code, output.getvalue(), errors.getvalue()

        code, output, errors = run('--decomp-dir', self.draft, '--destination', self.out / 'cards')
        self.assertEqual((code, output, json.loads(errors)['error']['code']), (2, '', 'BRIDGE_UNREVIEWED'))
        code, output, errors = run('--decomp-dir', self.draft, '--destination', self.out / 'cards', '--allow-unreviewed',
                                   '--layer-spacing', .05, '--scale-meters', 2)
        report = json.loads(output)
        self.assertEqual((code, errors, report['layer_spacing_m'], report['scale_m']), (0, '', .05, 2))
        self.assertNotIn(self.out.name, output)
        self.assertEqual(report['glb']['sha256'], sha256(self.out / 'cards/hero.glb'))

    # Defined only where the validator is installed, so that no platform reports a skip.
    if os.environ.get('HATCH_RIG_INTEROP_TEST') == '1':
        def test_khronos_validator_reports_no_errors(self):
            from rig_interop import validate_gltf
            for root in (self.approved, self.draft):
                report = validate_gltf(self.convert(root, root.name, allow_unreviewed=True)[1])
                self.assertTrue(report['ok'])
                self.assertEqual((report['issues']['numErrors'], report['issues']['numWarnings']), (0, 0))


if __name__ == '__main__':
    unittest.main()
