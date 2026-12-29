"""Admission must recheck retained native importer payload bytes."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import director_capabilities as cap
from rig_errors import RigError
from test_director_capabilities import request


OPERATIONS = ('importer.obj', 'importer.glb')


class ImportEvidenceTests(unittest.TestCase):
    def test_payload_changes_and_missing_dependencies_after_relocation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve() / 'evidence'
            result = cap.probe(request(OPERATIONS, OPERATIONS), root)
            snapshot = deepcopy(result)
            payloads = {}
            receipt_bytes = {}
            for item in result['value']['capabilities']:
                self.assertTrue(item['execution_verified'], result['diagnostics'])
                reference, = item['probe_evidence']
                receipt_path = root / reference['path']
                receipt_bytes[reference['path']] = receipt_path.read_bytes()
                receipt = json.loads(receipt_bytes[reference['path']])
                self.assertEqual((receipt['execution']['vertices'], receipt['execution']['triangles']), (3, 1))
                self.assertEqual(receipt['payloads'], reference['dependencies'])
                payload, = reference['dependencies']
                self.assertEqual(Path(payload['path']).suffix, '.' + item['operation'].split('.')[1])
                payloads[item['operation']] = payload['path']

            self.assertEqual(set(payloads), set(OPERATIONS))
            self.assertEqual(len(set(payloads.values())), 2)
            cap.assert_admission(result, OPERATIONS, evidence_root=root)
            relocated = root.parent / 'relocated'
            shutil.move(str(root), str(relocated))
            root = relocated
            cap.assert_admission(result, OPERATIONS, evidence_root=root)
            result_bytes = (root / 'result.json').read_bytes()

            for operation in OPERATIONS:
                other = next(op for op in OPERATIONS if op != operation)
                path = root / payloads[operation]
                original = path.read_bytes()
                # Change a vertex coordinate, not the receipt or the file length.
                if operation == 'importer.obj':
                    mutated = original.replace(b'v 1 0 0', b'v 2 0 0', 1)
                else:
                    import struct
                    marker = struct.pack('<9f', 0, 0, 0, 1, 0, 0, 0, 1, 0)
                    self.assertEqual(original.count(marker), 1)
                    mutated = original.replace(marker, struct.pack('<9f', 0, 0, 0, 2, 0, 0, 0, 1, 0), 1)
                self.assertNotEqual(mutated, original)
                self.assertEqual(len(mutated), len(original))
                for mode, code in (('changed', 'DIRECTOR_HASH'), ('missing', 'DIRECTOR_PATH')):
                    with self.subTest(operation=operation, mode=mode):
                        if mode == 'changed':
                            path.write_bytes(mutated)
                        else:
                            path.unlink()
                        try:
                            self.assertEqual(result, snapshot)
                            self.assertEqual((root / 'result.json').read_bytes(), result_bytes)
                            for name, data in receipt_bytes.items():
                                self.assertEqual((root / name).read_bytes(), data)
                            cap.assert_admission(result, [other], evidence_root=root)
                            for required in ([operation], list(OPERATIONS), list(reversed(OPERATIONS))):
                                with self.assertRaises(RigError) as failure:
                                    cap.assert_admission(result, required, evidence_root=root)
                                self.assertEqual(failure.exception.report['code'], code)
                                self.assertIn(payloads[operation], failure.exception.report['message'])
                        finally:
                            path.write_bytes(original)
                        cap.assert_admission(result, OPERATIONS, evidence_root=root)


if __name__ == '__main__':
    unittest.main()
