import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from vfx_volume_fields import cumulus_density


class ValidationTests(unittest.TestCase):
    def test_bad_requests_and_memory_limit_before_numpy(self):
        for kwargs in (
            {'dimensions': (100000, 100000, 100000)},
            {'dimensions': (10, 10, 10), 'memory_limit': 4000},
            {'dimensions': (2, 10, 10)},
            {'dimensions': (10, 10, 10), 'seed': -1},
            {'dimensions': (10, 10, 10), 'max_density': float('nan')},
            {'dimensions': (10, 10, 10), 'octaves': 0},
            {'dimensions': (10, 10, 10), 'frequency': float('inf')},
        ):
            with self.subTest(kwargs=kwargs), patch('vfx_volume_fields._numpy', side_effect=AssertionError('allocated')):
                with self.assertRaises(RigError):
                    cumulus_density(**kwargs)


if __name__ == '__main__':
    unittest.main()
