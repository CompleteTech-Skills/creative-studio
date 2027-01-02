"""Subprocess coverage for Render3D delivery commands."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'tests')]
from rig_errors import atomic_json, sha256
import test_render3d_verify as fixtures


class Render3DDeliveryCLI(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.request, self.result, self.delivery, self.snapshot, self.backend = fixtures.ImageVerification().scene_result(self.root)
        from render3d_verify import verify_result
        report = verify_result(self.request, self.result, self.delivery, snapshot_root=self.snapshot, expected_backend=self.backend)
        atomic_json(self.delivery / 'verification.json', report)
        atomic_json(self.delivery / 'manifest.json', {'images': self.result['images']})
        def ref(name):
            path = self.delivery / name
            return {'path': name, 'sha256': sha256(path), 'bytes': path.stat().st_size}
        self.result['manifest'] = ref('manifest.json')
        self.result['verification'] = {'status': 'passed', 'verifier': report['verifier'], 'evidence': ref('verification.json')}
        atomic_json(self.delivery / 'result.json', self.result)
        self.request_path = self.root / 'request.json'
        self.backend_path = self.root / 'backend.json'
        atomic_json(self.request_path, self.request)
        atomic_json(self.backend_path, self.backend)
        self.result_path = self.delivery / 'result.json'

    def command(self, *args):
        return subprocess.run([sys.executable, str(ROOT / 'scripts' / 'render3d.py'), *map(str, args)], cwd=ROOT, text=True, capture_output=True)

    def report(self, process):
        self.assertTrue(process.stdout.strip(), process.stderr)
        return json.loads(process.stdout)

    def verify_command(self, snapshot=None):
        return self.command('verify-result', '--request', self.request_path, '--result', self.result_path,
                            '--delivery', self.delivery, '--snapshot', snapshot or self.snapshot,
                            '--expected-backend', self.backend_path)

    def test_contract_validation_is_distinct_from_payload_verification(self):
        checked = self.command('validate', self.request_path)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertEqual(self.report(checked)['evidence'], 'contract-only')
        verified = self.verify_command()
        self.assertEqual(verified.returncode, 0, verified.stderr)
        report = self.report(verified)
        self.assertEqual(report['status'], 'passed')
        self.assertGreater(report['decoded_images'], 0)

    def test_archive_restore_round_trip(self):
        archive = self.root / 'delivery.zip'
        created = self.command('archive', '--delivery', self.delivery, '--destination', archive,
                               '--request', self.request_path, '--snapshot', self.snapshot)
        self.assertEqual(created.returncode, 0, created.stderr)
        self.assertEqual(self.report(created)['status'], 'passed')
        restored = self.root / 'restored'
        result = self.command('restore', '--archive', archive, '--destination', restored)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.report(result)['status'], 'passed')
        self.assertTrue((restored / 'result.json').is_file())

    def test_substituted_frame_fails_payload_verification(self):
        frame = self.delivery / self.result['images'][0]['file']['path']
        frame.write_bytes(frame.read_bytes() + b'substituted')
        failed = self.verify_command()
        self.assertEqual(failed.returncode, 2)
        self.assertIn('category', self.report(failed))

    def test_stale_snapshot_fails_verification(self):
        stale = self.root / 'stale-snapshot'
        stale.mkdir()
        (stale / 'snapshot.json').write_bytes((self.snapshot / 'snapshot.json').read_bytes() + b' ')
        failed = self.verify_command(stale)
        self.assertEqual(failed.returncode, 2)
        self.assertEqual(self.report(failed).get('category'), 'stale-asset')

    def test_restore_refuses_occupied_destination(self):
        archive = self.root / 'delivery.zip'
        created = self.command('archive', '--delivery', self.delivery, '--destination', archive,
                               '--request', self.request_path, '--snapshot', self.snapshot)
        self.assertEqual(created.returncode, 0, created.stderr)
        occupied = self.root / 'occupied'
        occupied.mkdir()
        (occupied / 'keep.txt').write_text('preserve', encoding='utf-8')
        failed = self.command('restore', '--archive', archive, '--destination', occupied)
        self.assertEqual(failed.returncode, 2)
        self.assertIn('category', self.report(failed))
        self.assertEqual((occupied / 'keep.txt').read_text(encoding='utf-8'), 'preserve')


if __name__ == '__main__':
    unittest.main()
