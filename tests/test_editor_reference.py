"""Native reference integrity at the Editor3D adapter boundary."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from editor3d_adapters import verify_native_reference
from rig_errors import RigError

REFERENCE = json.loads(
    (ROOT / 'examples/editor3d-contracts/asset.json').read_text()
)['native']


class EditorReferenceIntegrity(unittest.TestCase):
    def test_payload_identity_replacement_missing_restore_and_immutability(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / REFERENCE['file']['path']
            path.parent.mkdir(parents=True, exist_ok=True)
            # Copy the referenced fixture to the temporary root using its declared
            # relative path; the fixture itself remains untouched.
            source = ROOT / REFERENCE['file']['path']
            original = source.read_bytes()
            path.write_bytes(original)
            reference = copy.deepcopy(REFERENCE)
            document_before = copy.deepcopy(reference)

            self.assertEqual(verify_native_reference(reference, root)['status'],
                             'valid-native-contract')
            self.assertEqual(reference, document_before)
            self.assertEqual(path.read_bytes(), original)

            changed = bytes([original[0] ^ 1]) + original[1:]
            path.write_bytes(changed)
            with self.assertRaises(RigError) as replaced:
                verify_native_reference(reference, root)
            self.assertEqual(replaced.exception.report['code'], 'EDITOR3D_HASH')
            diagnostic = (str(replaced.exception) + str(replaced.exception.report)
                          + ''.join(traceback.format_exception(replaced.exception)))
            self.assertNotIn(folder, diagnostic)

            path.unlink()
            with self.assertRaises(RigError) as missing:
                verify_native_reference(reference, root)
            diagnostic = (str(missing.exception) + str(missing.exception.report)
                          + ''.join(traceback.format_exception(missing.exception)))
            self.assertNotIn(folder, diagnostic)

            path.write_bytes(original)
            self.assertEqual(verify_native_reference(reference, root)['status'],
                             'valid-native-contract')
            self.assertEqual(reference, document_before)
            self.assertEqual(path.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
