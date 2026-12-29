"""Offline end-to-end acceptance for the hair texture API and CLI."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import groom_textures as groom


class GroomTextureCliAcceptanceTests(unittest.TestCase):
    def test_api_and_cli_write_equivalent_decodable_five_map_sets(self):
        width, height, seed, strand_count = 48, 72, 23, 18
        expected = {
            'alpha_opacity.png', 'flow_map.png', 'root_tip_id.png',
            'normal_opengl.png', 'albedo_gradient.png',
        }
        api_maps = groom.generate_textures(
            width=width, height=height, seed=seed, strand_count=strand_count)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            api_dir, cli_dir, repeat_cli_dir, other_seed_dir = (
                base / name for name in ('api', 'cli', 'repeat-cli', 'other-seed'))
            api_dir.mkdir()
            for name, payload in api_maps.items():
                (api_dir / f'{name}.png').write_bytes(payload)

            for output_dir, output_seed in (
                    (cli_dir, seed), (repeat_cli_dir, seed), (other_seed_dir, seed + 1)):
                subprocess.run([
                    sys.executable, str(ROOT / 'scripts/groom_textures.py'), str(output_dir),
                    '--width', str(width), '--height', str(height), '--seed', str(output_seed),
                    '--strand-count', str(strand_count),
                ], check=True, capture_output=True, text=True)

            self.assertEqual({p.name for p in api_dir.iterdir()}, expected)
            self.assertEqual({p.name for p in cli_dir.iterdir()}, expected)
            self.assertEqual({p.name for p in repeat_cli_dir.iterdir()}, expected)
            self.assertEqual({p.name for p in other_seed_dir.iterdir()}, expected)

            api_pixels, other_pixels = {}, {}
            modes = {
                'alpha_opacity.png': 'L', 'flow_map.png': 'RGB',
                'root_tip_id.png': 'L', 'normal_opengl.png': 'RGB',
                'albedo_gradient.png': 'RGB',
            }
            for filename in sorted(expected):
                api_bytes = (api_dir / filename).read_bytes()
                cli_bytes = (cli_dir / filename).read_bytes()
                repeat_cli_bytes = (repeat_cli_dir / filename).read_bytes()
                self.assertEqual(api_bytes, cli_bytes, filename)
                self.assertEqual(api_bytes, repeat_cli_bytes, filename)
                for directory, collected in (
                        (api_dir, api_pixels), (cli_dir, {}), (repeat_cli_dir, {}),
                        (other_seed_dir, other_pixels)):
                    with Image.open(directory / filename) as image:
                        image.load()
                        self.assertEqual(image.size, (width, height), filename)
                        self.assertEqual(image.mode, modes[filename], filename)
                        collected[filename] = np.array(image)

            np.testing.assert_array_equal(api_pixels['root_tip_id.png'][0, :], 0)
            np.testing.assert_array_equal(api_pixels['root_tip_id.png'][-1, :], 255)
            self.assertFalse(np.array_equal(
                api_pixels['alpha_opacity.png'], other_pixels['alpha_opacity.png']))
            np.testing.assert_array_equal(
                api_pixels['root_tip_id.png'], other_pixels['root_tip_id.png'])


if __name__ == '__main__':
    unittest.main()
