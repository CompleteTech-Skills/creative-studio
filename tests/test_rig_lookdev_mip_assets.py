"""Encoded mip derivatives preserve texture semantics and stay within budgets."""
import hashlib
import io
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import lookdev_mip_assets as mip_assets
import lookdev_textures as textures
from rig_errors import RigError


def png(array):
    output = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(output, format='PNG')
    return output.getvalue()


class MipAssetTests(unittest.TestCase):
    def make_assets(self, pixels, role='base-color', encoding='linear-srgb', limits=None):
        source = png(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))
        result = mip_assets.build_mip_assets(source, role=role, encoding=encoding,
                                             limits=limits or textures.Limits())
        return source, result

    def check_manifest(self, source, result, role, encoding):
        self.assertEqual(result['source_sha256'], hashlib.sha256(source).hexdigest())
        self.assertEqual(result['role'], role)
        self.assertEqual(result['encoding'], encoding)
        self.assertTrue(result['generator'])
        self.assertTrue(result['operation_version'])
        self.assertGreaterEqual(len(result['levels']), 1)
        for level in result['levels']:
            payload = level['png']
            self.assertEqual(level['encoded_length'], len(payload))
            self.assertEqual(level['sha256'], hashlib.sha256(payload).hexdigest())
            self.assertEqual((level['width'], level['height']),
                             (textures.decode_texture(payload, role=role, encoding=encoding).width,
                              textures.decode_texture(payload, role=role, encoding=encoding).height))

    def test_odd_dimensions_transparent_edges_and_quantized_alpha_color_mips(self):
        rgba = np.array([
            [[255, 0, 0, 0], [0, 0, 255, 64], [0, 255, 0, 128]],
            [[0, 255, 255, 192], [255, 255, 0, 255], [255, 0, 255, 32]],
            [[32, 80, 160, 220], [220, 60, 30, 180], [40, 240, 90, 100]],
        ], dtype=np.uint8)
        source = rgba.tobytes()
        stream = io.BytesIO(); Image.fromarray(rgba).save(stream, format='PNG'); source = stream.getvalue()
        original = source[:]
        decoded = textures.decode_texture(source, role='base-color', encoding='linear-srgb')
        expected = [decoded.pixels] + textures.mipmaps(decoded)
        result = mip_assets.build_mip_assets(source, role='base-color', encoding='linear-srgb')
        self.assertEqual(source, original)
        self.check_manifest(source, result, 'base-color', 'linear-srgb')
        self.assertEqual([(x['width'], x['height']) for x in result['levels']],
                         [(3, 3), (1, 1)])
        for level, pixels in zip(result['levels'], expected):
            actual = textures.decode_texture(level['png'], role='base-color', encoding='linear-srgb')
            np.testing.assert_allclose(actual.pixels, pixels, atol=1 / 255 + 1e-6, rtol=0)
        self.assertEqual(result, mip_assets.build_mip_assets(source, role='base-color', encoding='linear-srgb'))

    def test_srgb_color_data_map_and_normal_roles_keep_their_encoding(self):
        color = np.array([[[128, 64, 200, 255], [20, 240, 80, 128]],
                          [[200, 30, 80, 200], [60, 90, 250, 32]]], dtype=np.uint8)
        for role, encoding, pixels in (
            ('base-color', 'srgb', color),
            ('roughness', 'data', color),
            ('normal', 'data', np.array([[[128, 128, 255, 255], [180, 128, 240, 255]],
                                         [[128, 180, 240, 255], [75, 128, 250, 255]]], dtype=np.uint8)),
        ):
            with self.subTest(role=role):
                buf = io.BytesIO(); Image.fromarray(pixels).save(buf, format='PNG')
                source = buf.getvalue()
                initial = textures.decode_texture(source, role=role, encoding=encoding)
                expected = [initial.pixels] + textures.mipmaps(initial)
                result = mip_assets.build_mip_assets(source, role=role, encoding=encoding)
                self.check_manifest(source, result, role, encoding)
                for level, oracle in zip(result['levels'], expected):
                    actual = textures.decode_texture(level['png'], role=role, encoding=encoding)
                    np.testing.assert_allclose(actual.pixels, oracle, atol=1 / 255 + 1e-6, rtol=0)

    def test_single_pixel_yields_one_encoded_level(self):
        source = png(np.array([[[50, 100, 210, 128]]], dtype=np.uint8))
        result = mip_assets.build_mip_assets(source, role='base-color', encoding='srgb')
        self.assertEqual(len(result['levels']), 1)
        self.assertEqual((result['levels'][0]['width'], result['levels'][0]['height']), (1, 1))
        actual = textures.decode_texture(result['levels'][0]['png'], role='base-color', encoding='srgb')
        expected = textures.decode_texture(source, role='base-color', encoding='srgb')
        np.testing.assert_allclose(actual.pixels, expected.pixels, atol=1 / 255 + 1e-6, rtol=0)

    def test_invalid_role_and_aggregate_budgets_fail_cleanly(self):
        source = png(np.full((4, 4, 4), 128, dtype=np.uint8))
        for kwargs in (
            {'role': 'environment', 'encoding': 'data'},
            {'role': 'roughness', 'encoding': 'linear-srgb'},
            {'role': ['base-color'], 'encoding': 'linear-srgb'},
            {'role': 'base-color', 'encoding': ['linear-srgb']},
            {'role': 'base-color', 'encoding': 'linear-srgb', 'limits': textures.Limits(pixels=20)},
            # Each encoded level fits in 80 bytes; the retained pyramid does not.
            {'role': 'base-color', 'encoding': 'linear-srgb', 'limits': textures.Limits(output_bytes=80)},
            # Source decode fits, but the builder's retained/intermediate mip set does not.
            {'role': 'base-color', 'encoding': 'linear-srgb', 'limits': textures.Limits(working_bytes=1800)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(RigError):
                mip_assets.build_mip_assets(source, **kwargs)

    def test_hdr_values_are_rejected_instead_of_clipped_to_eight_bit(self):
        fixture = Path(__file__).parent / 'fixtures' / 'lookdev-textures' / 'float32-NO_COMPRESSION.exr'
        source = fixture.read_bytes()
        with self.assertRaises(RigError):
            mip_assets.build_mip_assets(source, role='environment', encoding='linear-srgb')


if __name__ == '__main__':
    unittest.main()
