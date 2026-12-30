"""Exact cut playback for saved Editor3D shot references."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import editor3d_shot_sequence as sequence
import editor3d_contracts
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]


def shot_document(ident, duration, fps, camera):
    value = json.loads((ROOT / 'examples/scene3d-contracts/example-shot.json').read_text())
    value.update(id=ident, duration_frames=duration,
                 fps={'numerator': fps[0], 'denominator': fps[1]}, camera=camera)
    return value


def write_pin(root, document):
    payload = json.dumps(document, sort_keys=True, separators=(',', ':')).encode()
    name = document['id'] + '.json'
    (root / name).write_bytes(payload)
    return {'owner': 'scene3d', 'id': document['id'], 'version': '1.0.0',
            'native_kind': 'scene3d-shot',
            'file': {'path': name, 'sha256': hashlib.sha256(payload).hexdigest(),
                     'bytes': len(payload), 'media_type': 'application/json'}}


class Editor3DShotSequenceTests(unittest.TestCase):
    def project(self, pins):
        value = json.loads((ROOT / 'examples/editor3d-contracts/project.json').read_text())
        value['shots'] = pins
        return value

    def test_resolves_exact_durations_and_maps_cuts_with_each_shots_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = write_pin(root, shot_document('first', 24, (24, 1), 'camera-a'))
            second = write_pin(root, shot_document('second', 12, (30000, 1001), 'camera-b'))
            project = self.project([first, second])
            resolved = sequence.resolve_sequence(project, root)
            self.assertEqual([x['start_seconds'] for x in resolved], [Fraction(0), Fraction(1)])
            self.assertEqual([x['end_seconds'] for x in resolved],
                             [Fraction(1), Fraction(1) + Fraction(1001, 2500)])
            self.assertEqual(sequence.sample_sequence(resolved, 23)['shot_id'], 'first')
            cut = sequence.sample_sequence(resolved, 24)
            self.assertEqual(cut['shot_id'], 'second')
            self.assertEqual(cut['camera_id'], 'camera-b')
            self.assertEqual(cut['local_time'], Fraction(0))
            fractional = sequence.sample_sequence(resolved, 25)
            self.assertEqual(fractional['shot_id'], 'second')
            self.assertEqual(fractional['local_sample_position'], Fraction(1250, 1001))
            self.assertEqual(sequence.sample_sequence(resolved, {'frame': 24, 'subframe_ticks': 500000})['shot_id'], 'second')
            self.assertIsNone(sequence.sample_sequence(resolved, {'frame': 33, 'subframe_ticks': 609600}))
            # Deterministic seeks are independent of the previously sampled frame.
            seeks = (25, 24, 0, 30, 12, 33, 47, 24, 25)
            expected = [sequence.sample_sequence(resolved, f) for f in seeks]
            replayed = [sequence.sample_sequence(resolved, f) for f in reversed(seeks)]
            self.assertEqual(expected, list(reversed(replayed)))
            self.assertEqual(expected[0]['shot_id'], 'second')
            self.assertEqual(expected[1]['shot_id'], 'second')
            self.assertEqual(expected[2]['shot_id'], 'first')
            self.assertEqual(expected[4]['local_position']['frame'], 12)

    def test_reorder_is_revision_checked_and_roundtrips_through_saved_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = write_pin(root, shot_document('first', 24, (24, 1), 'camera-a'))
            second = write_pin(root, shot_document('second', 12, (30, 1), 'camera-b'))
            project = self.project([first, second])
            result = sequence.reorder_shots(project, [1, 0], expected_revision=0, root=root)
            self.assertEqual([x['id'] for x in result['shots']], ['second', 'first'])
            self.assertEqual(project['shots'], [first, second])
            editor3d_contracts.validate_contract(result)
            path = root / 'project.json'
            path.write_text(json.dumps(result))
            reopened = editor3d_contracts.load_document(path)
            self.assertEqual(reopened['shots'], result['shots'])
            self.assertEqual([x['shot_id'] for x in sequence.resolve_sequence(reopened, root)],
                             ['second', 'first'])
            with self.assertRaises(RigError):
                sequence.reorder_shots(project, [1, 0], expected_revision=0,
                                       current_revision=1, root=root)

    def test_rejects_stale_digest_bad_permutations_and_unsupported_native_kinds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pin = write_pin(root, shot_document('first', 24, (24, 1), 'camera-a'))
            project = self.project([pin])
            (root / pin['file']['path']).write_text('{}')
            with self.assertRaises(RigError):
                sequence.resolve_sequence(project, root)
            for order in ([0, 0], [], [1], [True]):
                with self.subTest(order=order), self.assertRaises(RigError):
                    sequence.reorder_shots(project, order, expected_revision=0, root=root)
            unsupported = deepcopy(pin)
            unsupported['owner'] = 'production2d'
            unsupported['native_kind'] = 'shot'
            project['shots'] = [unsupported]
            with self.assertRaises(RigError):
                sequence.resolve_sequence(project, root)


if __name__ == '__main__':
    unittest.main()
