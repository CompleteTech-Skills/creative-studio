"""Read-only readiness checks for saved Editor3D assets and their closures."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from editor3d_asset_check import check_asset
from rig_errors import RigError


def saved_asset():
    return json.loads((ROOT / 'examples/editor3d-contracts/asset.json').read_text())


class Editor3DAssetCheckTests(unittest.TestCase):
    def test_real_saved_model_asset_is_ready_even_if_saved_flag_is_unvalidated(self):
        asset = saved_asset()
        self.assertEqual(asset['validation_status'], 'unvalidated')
        report = check_asset(asset, ROOT)
        self.assertEqual(report['status'], 'ready')
        self.assertGreater(report['unique_files'], 1)
        self.assertGreater(report['model3d_payloads_validated'], 0)

    def test_missing_nested_geometry_is_reported_at_affected_reference(self):
        asset = saved_asset()
        native_path = asset['native']['file']['path']
        model = json.loads((ROOT / native_path).read_text())
        nested = model['geometry']['path']
        source = model['sources'][0]['file']['path']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / native_path).parent.mkdir(parents=True)
            shutil.copy2(ROOT / native_path, root / native_path)
            (root / source).parent.mkdir(parents=True)
            shutil.copy2(ROOT / source, root / source)
            # The native manifest exists and is pinned; its geometry payload does not.
            report = check_asset(asset, root)
        self.assertEqual(report['status'], 'not-ready')
        self.assertTrue(any(item['status'] == 'missing-bytes' and item['reference'] == nested
                            for item in report['findings']))

    def test_repeated_dependency_is_counted_once_in_aggregate(self):
        asset = saved_asset()
        baseline = check_asset(asset, ROOT)
        asset['dependencies'] = [deepcopy(asset['native']), deepcopy(asset['native'])]
        report = check_asset(asset, ROOT)
        self.assertEqual(report['status'], 'ready')
        self.assertEqual(report['unique_files'], baseline['unique_files'])

    def test_thumbnail_and_license_evidence_share_the_native_manifest_file_once(self):
        asset = saved_asset()
        baseline = check_asset(asset, ROOT)
        shared = deepcopy(asset['native']['file'])
        asset['thumbnails'] = [deepcopy(shared)]
        asset['license']['evidence'] = deepcopy(shared)
        report = check_asset(asset, ROOT)
        self.assertEqual(report['status'], 'ready')
        self.assertEqual(report['unique_files'], baseline['unique_files'])
        self.assertEqual(report['unique_bytes'], baseline['unique_bytes'])

    def test_inconsistent_pin_is_changed_content(self):
        asset = saved_asset()
        asset['native']['file']['sha256'] = '0' * 64
        report = check_asset(asset, ROOT)
        self.assertEqual(report['status'], 'not-ready')
        self.assertTrue(any(item['status'] == 'changed-content'
                            and item['reference'] == asset['native']['file']['path']
                            for item in report['findings']))

    def test_unavailable_owner_is_reported_without_claiming_readiness(self):
        asset = saved_asset()
        unavailable = deepcopy(asset['native'])
        unavailable['owner'] = 'animation3d'
        asset['dependencies'] = [unavailable]
        report = check_asset(asset, ROOT)
        self.assertEqual(report['status'], 'not-ready')
        self.assertTrue(any(item['status'] == 'owner-unavailable'
                            for item in report['findings']))

    def test_explicit_aggregate_limits_stop_dependency_walk(self):
        asset = saved_asset()
        report = check_asset(asset, ROOT, max_files=1, max_bytes=10)
        self.assertEqual(report['status'], 'not-ready')
        self.assertTrue(report['findings'])

    def test_invalid_editor_document_is_rejected(self):
        asset = saved_asset()
        asset['validation_status'] = 'valid'
        del asset['license']
        with self.assertRaises(RigError):
            check_asset(asset, ROOT)


if __name__ == '__main__':
    unittest.main()
