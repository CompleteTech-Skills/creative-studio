import json
import os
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
            with self.subTest(present=present), patch.dict(os.environ, {'HATCH_BLENDER': ''}), patch('interop.importlib.util.find_spec', return_value=object() if present else None), patch('interop.shutil.which', side_effect=lambda name: '/tools/' + name if present else None):
                result = interop.capabilities()
            self.assertFalse(result['network_calls'])
            self.assertFalse(result['export_executed'])
            self.assertEqual(result['modules']['pxr']['available'], present)
            self.assertEqual(result['modules']['pygltflib']['available'], present)
            self.assertEqual(result['modules']['io_scene_vrm']['available'], present)
            self.assertEqual(result['tools']['usdchecker']['available'], present)
            self.assertEqual(result['tools']['blender']['available'], present)
            self.assertEqual(result['blender_usd_support'], 'unverified')

    def test_vrm_addon_discovered_independently_without_import(self):
        for installed in ('io_scene_vrm', 'pygltflib'):
            with self.subTest(installed=installed), tempfile.TemporaryDirectory() as folder:
                package = Path(folder, installed)
                package.mkdir()
                (package / '__init__.py').write_text(
                    "raise AssertionError('optional module imported')", encoding='utf-8'
                )
                result = subprocess.run(
                    [sys.executable, '-S', interop.__file__, 'capabilities'],
                    env={**os.environ, 'PYTHONPATH': folder},
                    capture_output=True, text=True, check=True,
                )
                report = json.loads(result.stdout)
                for name in ('io_scene_vrm', 'pygltflib'):
                    self.assertIs(report['modules'][name]['available'], name == installed)
                self.assertEqual(report['blender_usd_support'], 'unverified')
                self.assertFalse(report['export_executed'])

    def test_configured_blender_takes_precedence_over_path(self):
        with tempfile.TemporaryDirectory() as folder:
            configured = Path(folder) / 'configured-blender.exe'
            configured.touch()
            configured.chmod(0o755)
            for path_result in (None, 'other-blender'):
                with self.subTest(path_result=path_result), patch.dict(os.environ, {'HATCH_BLENDER': str(configured)}), patch('interop.shutil.which', return_value=path_result):
                    blender = interop.capabilities()['tools']['blender']
                self.assertEqual(blender, {'available': True, 'path': str(configured)})
            with patch.dict(os.environ, {'HATCH_BLENDER': str(configured / 'missing')}), patch('interop.shutil.which', return_value='other-blender'):
                self.assertEqual(interop.capabilities()['tools']['blender'], {'available': False, 'path': None})
            for env in ({}, {'HATCH_BLENDER': ''}):
                with self.subTest(env=env), patch.dict(os.environ, env, clear=True), patch('interop.shutil.which', return_value='path-blender'):
                    self.assertEqual(interop.capabilities()['tools']['blender'], {'available': True, 'path': 'path-blender'})

    @unittest.skipUnless(os.name == 'posix', 'requires POSIX execute permissions')
    def test_non_executable_blender_override_blocks_path_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            configured = Path(folder) / 'configured-blender'
            configured.touch()
            configured.chmod(0o644)
            with patch.dict(os.environ, {'HATCH_BLENDER': str(configured)}), patch(
                'interop.shutil.which', return_value='other-blender'
            ):
                self.assertEqual(interop.capabilities()['tools']['blender'], {'available': False, 'path': None})

    def test_blender_probe_error_preserves_other_capabilities(self):
        with (
            patch.dict(os.environ, {'HATCH_BLENDER': 'a' * 300 + '.exe'}),
            patch.object(Path, 'is_file', side_effect=OSError('filename too long')),
            patch('interop.importlib.util.find_spec', return_value=object()),
            patch('interop.shutil.which', return_value='on-path') as which,
        ):
            result = interop.capabilities()
        which.assert_called_once_with('usdchecker')
        self.assertEqual(result['tools']['blender'], {'available': False, 'path': None})
        self.assertEqual(result['tools']['usdchecker'], {'available': True, 'path': 'on-path'})
        self.assertTrue(result['modules']['pxr']['available'])

    def test_windows_blender_override_requires_exact_executable_extension(self):
        with tempfile.TemporaryDirectory() as folder:
            configured = Path(folder) / 'notes.txt'
            configured.touch()
            Path(folder, 'notes.txt.exe').touch()
            with (
                patch.object(sys, 'platform', 'win32'),
                patch.dict(os.environ, {'HATCH_BLENDER': str(configured), 'PATHEXT': '.COM;.EXE'}),
                patch('interop.os.access', return_value=True),
                patch('interop.shutil.which', return_value='on-path') as which,
            ):
                blender = interop.capabilities()['tools']['blender']
            self.assertEqual(blender, {'available': False, 'path': None})
            which.assert_called_once_with('usdchecker')

    def test_cli_rejects_deeply_nested_json(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'interop.py'
        nested = '[' * 20000 + '0' + ']' * 20000
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'request.json'
            path.write_text(
                '{"schema_version": 1, "kind": "usd-export-spec", '
                '"format": "usda", "upAxis": "Y", "metersPerUnit": 1, '
                '"material_mode": "UsdPreviewSurface", "include_camera": ' + nested + '}',
                encoding='utf-8',
            )
            result = subprocess.run([sys.executable, str(script), 'validate', '--file', str(path)],
                                    capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr, '')
        response = json.loads(result.stdout)
        self.assertIs(response['valid'], False)
        self.assertTrue(response['error'])

    def test_cli_preserves_numeric_precision(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'interop.py'
        template = ('{"schema_version": VERSION, "kind": "usd-export-spec", '
                    '"format": "usda", "upAxis": "Y", '
                    '"metersPerUnit": METERS, "material_mode": "UsdPreviewSurface"}')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'request.json'
            for field in ('VERSION', 'METERS'):
                for literal, valid in [
                    ('1', True), ('1.0', True), ('1e0', True),
                    ('1.0000000000000001', False), ('0.99999999999999999', False),
                    ('1e999999999999999999999', False), ('1e-999999999999999999999', False),
                ]:
                    with self.subTest(field=field, literal=literal):
                        values = {'VERSION': '1', 'METERS': '1'}
                        values[field] = literal
                        path.write_text(template.replace('VERSION', values['VERSION']).replace('METERS', values['METERS']), encoding='utf-8')
                        result = subprocess.run([sys.executable, str(script), 'validate', '--file', str(path)], capture_output=True, text=True)
                        self.assertEqual(result.returncode, 0 if valid else 1, result.stderr)
                        self.assertEqual(json.loads(result.stdout)['valid'], valid)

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
