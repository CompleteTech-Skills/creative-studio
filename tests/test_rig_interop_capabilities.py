import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import interop
from interop_contracts import validate_usd_export_spec


class InteropCapabilitiesTests(unittest.TestCase):
    def test_missing_and_installed_are_discovery_only(self):
        for present in (False, True):
            with self.subTest(present=present), patch('interop.importlib.util.find_spec', return_value=object() if present else None), patch('interop.shutil.which', side_effect=lambda name: '/tools/' + name if present else None):
                result = interop.capabilities()
            self.assertFalse(result['network_calls'])
            self.assertFalse(result['export_executed'])
            self.assertEqual(result['modules']['pxr']['available'], present)
            self.assertEqual(result['modules']['pygltflib']['available'], present)
            self.assertEqual(result['tools']['usdchecker']['available'], present)
            self.assertEqual(result['tools']['blender']['available'], present)
            self.assertEqual(result['blender_usd_support'], 'unverified')

    def test_capabilities_cli_json(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'interop.py'
        result = subprocess.run([sys.executable, '-S', str(script), 'capabilities'], capture_output=True, text=True, check=True)
        self.assertFalse(json.loads(result.stdout)['network_calls'])

    def test_usd_schema_and_cli_validation(self):
        valid = dict(schema_version=1, kind='usd-export-spec', format='usda', upAxis='Y', metersPerUnit=1.0, material_mode='UsdPreviewSurface', include_skel=True, include_camera=False, include_lights=True)
        for fmt in ('usda', 'usdc', 'usdz'):
            validate_usd_export_spec(dict(valid, format=fmt))
        validate_usd_export_spec({k: v for k, v in valid.items() if not k.startswith('include_')})
        for field, value in [('format', 'obj'), ('metersPerUnit', .01), ('metersPerUnit', True), ('upAxis', 'Z'), ('material_mode', 'other'), ('include_skel', 1), ('schema_version', 2), ('extra', 1)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_usd_export_spec(dict(valid, **{field: value}))
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'interop.py'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'request.json'
            for data, code in ((valid, 0), (dict(valid, format='vrm'), 1)):
                path.write_text(json.dumps(data), encoding='utf-8')
                result = subprocess.run([sys.executable, str(script), 'validate', '--file', str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, code)
                self.assertEqual(json.loads(result.stdout)['valid'], code == 0)

    def test_cli_rejects_duplicate_keys(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'interop.py'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'request.json'
            path.write_text(
                '{"schema_version": 1, "kind": "usd-export-spec", '
                '"format": "usda", "upAxis": "Z", "upAxis": "Y", '
                '"metersPerUnit": 1, "material_mode": "UsdPreviewSurface"}',
                encoding='utf-8',
            )
            result = subprocess.run([sys.executable, str(script), 'validate', '--file', str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            response = json.loads(result.stdout)
            self.assertFalse(response['valid'])
            self.assertIn('upAxis', response['error'])


if __name__ == '__main__':
    unittest.main()
