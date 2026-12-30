import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]
PROBE = REPO / 'scripts' / 'interop.py'


class InteropDiscoveryIsolationTests(unittest.TestCase):
    def run_probe(self, packages):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            empty_bin = root / 'empty-bin'
            empty_bin.mkdir()
            for name in packages:
                package = root / name
                package.mkdir()
                (package / '__init__.py').write_text("raise RuntimeError('must not import')\n", encoding='utf-8')
            env = {
                'PATH': str(empty_bin),
                'PYTHONPATH': str(root),
                'PYTHONNOUSERSITE': '1',
                'PYTHONDONTWRITEBYTECODE': '1',
                'HATCH_BLENDER': '',
                'HOME': str(root),
            }
            command = [sys.executable, '-S', str(PROBE), 'capabilities']
            inherited = os.environ.copy()
            for name in ('PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONUSERBASE'):
                inherited.pop(name, None)
            inherited.update(env)
            outputs = [subprocess.run(command, cwd=root, env=inherited,
                                      text=True, capture_output=True, check=True).stdout for _ in range(2)]
            return [json.loads(output) for output in outputs]

    def test_fake_optional_packages_are_discovered_without_importing_and_output_is_stable(self):
        reports = self.run_probe(('pxr', 'pygltflib', 'io_scene_vrm'))
        self.assertEqual(reports[0], reports[1])
        self.assertTrue(all(reports[0]['modules'][name]['available'] for name in ('pxr', 'pygltflib', 'io_scene_vrm')))
        self.assertFalse(reports[0]['network_calls'])
        self.assertFalse(reports[0]['export_executed'])
        self.assertEqual(reports[0]['blender_usd_support'], 'unverified')

    def test_single_fake_package_does_not_imply_other_packages_exist(self):
        reports = self.run_probe(('pxr',))
        modules = reports[0]['modules']
        self.assertTrue(modules['pxr']['available'])
        self.assertFalse(modules['pygltflib']['available'])
        self.assertFalse(modules['io_scene_vrm']['available'])


if __name__ == '__main__':
    unittest.main()
