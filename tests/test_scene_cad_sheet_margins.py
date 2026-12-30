"""Exercise exact sheet edge margins through the public CAD-CAM CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'scripts' / 'cad_cam.py'


def sheet(width, height, margin):
    return ('{"schema_version":1,"kind":"sheet-nest-spec",'
            f'"width_mm":{width},"height_mm":{height},"kerf_mm":0,'
            f'"edge_margin_mm":{margin},"rotations_deg":[0]}}')


class SheetMarginCli(unittest.TestCase):
    def run_raw(self, content):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'spec.json'
            path.write_text(content, encoding='utf-8')
            result = subprocess.run([sys.executable, str(CLI), 'validate', '--file', str(path)],
                                    capture_output=True, text=True, cwd=directory)
        payload = result.stdout if result.returncode == 0 else result.stderr
        return result.returncode, json.loads(payload)

    def test_shorter_dimension_sets_exact_margin_boundary_in_both_orientations(self):
        for width, height in ((100, 40), (40, 100)):
            for margin, succeeds in (("19.999999999999999999", True), ("20", False),
                                     ("20.000000000000000001", False)):
                with self.subTest(width=width, height=height, margin=margin):
                    code, result = self.run_raw(sheet(width, height, margin))
                    if succeeds:
                        self.assertEqual(code, 0, result)
                        self.assertEqual(result, {'ok': True, 'kind': 'sheet-nest-spec', 'schema_version': 1})
                    else:
                        self.assertEqual(code, 2, result)
                        self.assertFalse(result['ok'])
                        self.assertEqual(result['error']['code'], 'CAD_CAM_SHEET_AREA')

    def test_zero_margin_valid_and_negative_margin_structured_error(self):
        code, result = self.run_raw(sheet('100', '40', '0'))
        self.assertEqual(code, 0, result)
        self.assertTrue(result['ok'])
        code, result = self.run_raw(sheet('100', '40', '-0.000000000000000001'))
        self.assertEqual(code, 2, result)
        self.assertFalse(result['ok'])
        self.assertEqual(result['error']['code'], 'CAD_CAM_SCHEMA')
        self.assertIn('asset', result['error'])


if __name__ == '__main__':
    unittest.main()
