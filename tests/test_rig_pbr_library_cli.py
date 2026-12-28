"""Exercise offline material discovery through the actual command line."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from pbr_library_metals import metal_presets
from pbr_library_polymers import polymer_presets
from pbr_library_arch import presets as arch_presets
from pbr_library_soft_optics import presets as soft_presets


class DiscoveryTests(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / 'scripts' / 'pbr_library.py'), *args],
                              cwd=ROOT, capture_output=True)

    def test_inventory_and_show_preserve_records(self):
        expected = sorted(metal_presets() + polymer_presets() + arch_presets() + soft_presets(),
                          key=lambda item: item['id'])
        result = self.cli('list', '--json')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), expected)
        for record in expected:
            with self.subTest(id=record['id']):
                show = self.cli('show', record['id'], '--json')
                self.assertEqual(show.returncode, 0, show.stderr)
                self.assertEqual(json.loads(show.stdout), record)

    def test_search_and_empty_results(self):
        for query in ('titanium', 'TITANIUM', 'TITANIUM_SLATE'):
            result = self.cli('search', '--query', query, '--json')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([item['id'] for item in json.loads(result.stdout)], ['anodized_titanium_slate'])
        by_name = self.cli('search', '--query', 'RAW CONCRETE', '--json')
        self.assertEqual(by_name.returncode, 0, by_name.stderr)
        self.assertEqual([item['id'] for item in json.loads(by_name.stdout)], ['concrete_raw'])
        broad = self.cli('search', '--query', 'a', '--json')
        self.assertEqual(broad.returncode, 0, broad.stderr)
        ids = [item['id'] for item in json.loads(broad.stdout)]
        self.assertGreater(len(ids), 1)
        self.assertEqual(ids, sorted(ids))
        result = self.cli('search', '--query', 'no-such-material', '--json')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [])

    def test_exact_unknown_id_and_stable_json(self):
        for name in ('missing', 'ANODIZED_TITANIUM_SLATE'):
            result = self.cli('show', name, '--json')
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(result.stderr)
        for args in (('list', '--json'), ('search', '--query', 'a', '--json'),
                     ('show', 'anodized_titanium_slate', '--json')):
            first, second = self.cli(*args), self.cli(*args)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stdout, second.stdout)

    def test_readable_output(self):
        for args in (('list',), ('search', '--query', 'titanium'), ('show', 'anodized_titanium_slate')):
            result = self.cli(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b'anodized_titanium_slate', result.stdout)
            self.assertIn(b'Anodized titanium slate', result.stdout)


if __name__ == '__main__':
    unittest.main()
