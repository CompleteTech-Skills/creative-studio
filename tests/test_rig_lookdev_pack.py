import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'lookdev_pack.py'


def png(path, values):
    Image.fromarray(np.array(values, dtype=np.uint8)).save(path)


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)


class PackTests(unittest.TestCase):
    def test_orm_channels_defaults_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); a = root/'a.png'; b = root/'b.png'; out = root/'out.png'
            png(a, [[0, 128], [255, 31]]); png(b, [[5, 7], [9, 11]])
            result = run('pack-orm', '--occlusion', a, '--metallic', b, '--output', out)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(np.array(Image.open(out)).tolist(), [[[0,255,5,255],[128,255,7,255]],[[255,255,9,255],[31,255,11,255]]])
            receipt = json.loads(result.stdout)
            self.assertEqual(receipt['sources']['occlusion']['sha256'], hashlib.sha256(a.read_bytes()).hexdigest())
            self.assertEqual(receipt['sha256'], hashlib.sha256(out.read_bytes()).hexdigest())
            self.assertEqual(receipt['sources']['roughness']['default'], 1.0)

    def test_aggregate_budget_and_remaining_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); a = root/'a.png'; b = root/'b.png'; out = root/'out.png'
            png(a, [[10, 20], [30, 40]]); png(b, [[50, 60], [70, 80]])
            single = run('pack-orm', '--roughness', a, '--max-working-bytes', '1500', '--output', out)
            self.assertEqual(single.returncode, 0, single.stderr)
            self.assertEqual(np.array(Image.open(out)).tolist(), [[[255,10,0,255],[255,20,0,255]],[[255,30,0,255],[255,40,0,255]]])
            out.unlink()
            combined = run('pack-orm', '--roughness', a, '--metallic', b, '--max-working-bytes', '1500', '--output', out)
            self.assertNotEqual(combined.returncode, 0)
            self.assertIn('Aggregate working-set', combined.stderr)
            self.assertFalse(out.exists())
            too_large = run('pack-orm', '--roughness', a, '--max-resolution', '1', '--output', out)
            self.assertNotEqual(too_large.returncode, 0)
            self.assertFalse(out.exists())

    def test_normal_round_trip_and_orientation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); src = root/'src.png'; mid = root/'mid.png'; out = root/'out.png'
            values = [[[1, 0, 3, 4], [250, 127, 99, 8]], [[23, 255, 123, 64], [0, 128, 255, 255]]]
            png(src, values)
            first = run('convert-normal', '--input', src, '--direction', 'directx-to-opengl', '--output', mid)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(json.loads(first.stdout)['orientation'], 'opengl-positive-y')
            expected = np.array(values, dtype=np.uint8); expected[:,:,1] = 255 - expected[:,:,1]
            np.testing.assert_array_equal(np.array(Image.open(mid)), expected)
            second = run('convert-normal', '--input', mid, '--direction', 'opengl-to-directx', '--output', out)
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(json.loads(second.stdout)['orientation'], 'directx-negative-y')
            np.testing.assert_array_equal(np.array(Image.open(out)), np.array(values, dtype=np.uint8))

    def test_failures_do_not_write_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); a = root/'a.png'; b = root/'b.png'; out = root/'out.png'
            png(a, [[1,2],[3,4]]); png(b, [[1]])
            for args in [('pack-orm','--occlusion',a,'--roughness',b), ('pack-orm','--occlusion',a,'--max-working-bytes','100'), ('pack-orm',), ('convert-normal','--input',a,'--direction','directx-to-opengl','--max-output-bytes','1')]:
                result = run(*args, '--output', out)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(out.exists())
            out.write_bytes(b'keep')
            result = run('pack-orm', '--occlusion', a, '--output', out)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(out.read_bytes(), b'keep')


if __name__ == '__main__': unittest.main()
