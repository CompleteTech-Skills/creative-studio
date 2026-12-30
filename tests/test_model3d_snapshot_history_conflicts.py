"""Generated project history paths must be checked with supplied payloads."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from rig_errors import RigError
from scene3d_example import build_example
from scene3d_snapshot import snapshot_project


class SnapshotHistoryConflictTests(unittest.TestCase):
    @staticmethod
    def source_bytes(source):
        return {path.relative_to(source): path.read_bytes()
                for path in source.rglob('*') if path.is_file()}

    def test_generated_history_conflicts_are_rejected_before_staging(self):
        for payload_path in ('HISTORY',):
            with self.subTest(payload_path=payload_path), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                source = root / 'source'
                build_example(source)
                original_project = (source / 'project.json').read_bytes()
                digest = hashlib.sha256(original_project).hexdigest()
                generated = f'history/project-{digest}.json'
                before = self.source_bytes(source)

                with self.assertRaises(RigError) as caught:
                    snapshot_project(source, root / 'rejected', extra_payloads={payload_path: b'conflict'})

                self.assertEqual(caught.exception.report['code'], 'SCENE3D_SNAPSHOT_PATH')
                self.assertNotIn(str(root), str(caught.exception.report))
                self.assertEqual(sorted(path.name for path in root.iterdir()), ['source'])
                self.assertEqual(before, self.source_bytes(source))

                nested = generated + '/child.bin'
                with self.assertRaises(RigError) as nested_caught:
                    snapshot_project(source, root / 'nested-rejected', extra_payloads={nested: b'conflict'})
                self.assertEqual(nested_caught.exception.report['code'], 'SCENE3D_SNAPSHOT_PATH')
                self.assertNotIn(str(root), str(nested_caught.exception.report))
                self.assertEqual(sorted(path.name for path in root.iterdir()), ['source'])
                self.assertEqual(before, self.source_bytes(source))

    def test_nonconflicting_payload_coexists_with_generated_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            build_example(source)
            original_project = (source / 'project.json').read_bytes()
            original_digest = hashlib.sha256(original_project).hexdigest()
            payload_path = 'history/notes.bin'
            payload = b'preserve these supplied bytes'

            receipt = snapshot_project(source, root / 'published',
                                       extra_payloads={payload_path: payload})

            generated = f'history/project-{original_digest}.json'
            self.assertEqual((root / 'published' / generated).read_bytes(), original_project)
            self.assertEqual((root / 'published' / payload_path).read_bytes(), payload)
            self.assertEqual(receipt['inventory'][generated]['sha256'], original_digest)
            self.assertEqual(receipt['inventory'][payload_path]['sha256'], hashlib.sha256(payload).hexdigest())


if __name__ == '__main__':
    unittest.main()
