"""Cross-input Scene3D snapshot path preflight regressions."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from rig_errors import RigError
from scene3d_contracts import load_project
from scene3d_example import build_example
from scene3d_snapshot import snapshot_project


class SnapshotCrossInputPaths(unittest.TestCase):
    def test_file_directory_conflicts_across_inputs_fail_before_staging(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            bundle = build_example(source)
            source_before = {
                path.relative_to(source): path.read_bytes()
                for path in source.rglob('*') if path.is_file()
            }
            document = deepcopy(bundle['documents']['example-prefab.json'])
            document['version'] = '1.0.1'

            cases = [
                ('extra file is derived parent',
                 {'extra_payloads': {'shared/file.bin': b'payload'},
                  'derived_documents': {'shared/file.bin/child.json': document}}),
                ('derived file is extra parent',
                 {'derived_documents': {'shared/file.bin': document},
                  'extra_payloads': {'shared/file.bin/child.bin': b'payload'}}),
                ('case-folded parent',
                 {'extra_payloads': {'Shared/file.bin': b'payload'},
                  'derived_documents': {'shared/FILE.BIN/child.json': document}}),
                ('long multibyte component',
                 {'extra_payloads': {'é' * 128 + '/extra.bin': b'payload'},
                  'derived_documents': {'é' * 128 + '/child.json': document}}),
            ]
            for name, supplied in cases:
                with self.subTest(name=name):
                    destination = root / 'rejected'
                    with self.assertRaises(RigError) as caught:
                        snapshot_project(source, destination, **supplied)
                    self.assertEqual(caught.exception.report['code'], 'SCENE3D_SNAPSHOT_PATH')
                    self.assertFalse(destination.exists())
                    self.assertEqual(
                        sorted(path.name for path in root.iterdir()), ['source'])
                    self.assertEqual(
                        source_before,
                        {path.relative_to(source): path.read_bytes()
                         for path in source.rglob('*') if path.is_file()})

    def test_correctly_spelled_shared_directory_reopens_both_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'source'
            bundle = build_example(source)
            document = deepcopy(bundle['documents']['example-prefab.json'])
            document['version'] = '1.0.1'
            document_path = 'shared/generated-prefab.json'
            payload_path = 'shared/extra.bin'
            payload = b'exact supplied payload'

            destination = root / 'published'
            snapshot_project(
                source, destination,
                derived_documents={document_path: document},
                extra_payloads={payload_path: payload})

            reopened = load_project(destination)
            self.assertEqual((destination / payload_path).read_bytes(), payload)
            self.assertEqual(reopened['documents'][document_path], document)


if __name__ == '__main__':
    unittest.main()
