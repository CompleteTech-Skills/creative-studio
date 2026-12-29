"""Exact decimal coverage for fractional spectral illuminant grids."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from lookdev_photometry_contracts import validate
from rig_errors import RigError


class FractionalGridTests(unittest.TestCase):
    def setUp(self):
        self.request = {
            'schema_version': 1,
            'kind': 'spectral-illuminant-spec',
            'wavelength_start_nm': Decimal('380.0'),
            'wavelength_end_nm': Decimal('380.3'),
            'd_lambda_nm': Decimal('0.1'),
            'weights': [Decimal('0'), Decimal('0.25'), Decimal('0.75'), Decimal('0')],
            'observer': 'CIE_1931_2DEG',
            'color_space': 'ACEScg',
        }

    def test_validator_accepts_exact_decimal_grid_unchanged(self):
        before = copy.deepcopy(self.request)
        result = validate(self.request)
        self.assertIs(result, self.request)
        self.assertEqual(self.request, before)
        self.assertEqual(Decimal('380.0') + Decimal('0.1') * 3, Decimal('380.3'))

    def test_validator_rejects_off_grid_endpoint_and_wrong_weight_count(self):
        changed_endpoint = copy.deepcopy(self.request)
        changed_endpoint['wavelength_end_nm'] = Decimal('380.3000000000000001')
        changed_count = copy.deepcopy(self.request)
        changed_count['weights'].pop()
        for request in (changed_endpoint, changed_count):
            with self.subTest(request=request):
                with self.assertRaises(RigError) as caught:
                    validate(request)
                self.assertEqual(caught.exception.report['code'], 'PHOTOMETRY_GRID')

    def test_cli_accepts_and_rejects_fractional_grid_without_editing_files(self):
        script = ROOT / 'scripts' / 'lookdev_photometry.py'
        good = b'{"schema_version":1,"kind":"spectral-illuminant-spec","wavelength_start_nm":380.0,"wavelength_end_nm":380.3,"d_lambda_nm":0.1,"weights":[0,0.25,0.75,0],"observer":"CIE_1931_2DEG","color_space":"ACEScg"}\n'
        bad_endpoint = good.replace(b'380.3', b'380.3000000000000001')
        bad_count = good.replace(b'[0,0.25,0.75,0]', b'[0,0.25,0.75]')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'request.json'
            for payload, accepted in ((good, True), (bad_endpoint, False), (bad_count, False)):
                with self.subTest(accepted=accepted, payload=payload):
                    path.write_bytes(payload)
                    before = path.read_bytes()
                    result = subprocess.run(
                        [sys.executable, '-S', str(script), 'validate', '--file', str(path)],
                        capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode == 0, accepted, result.stderr)
                    self.assertEqual(path.read_bytes(), before)
                    if not accepted:
                        response = json.loads(result.stderr)
                        self.assertFalse(response['valid'])
                        self.assertIn('Weights must cover', response['error'])


if __name__ == '__main__':
    unittest.main()
