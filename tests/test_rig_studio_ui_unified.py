"""Offline bundle contract for side-by-side sprite and rig review."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rig_errors import RigError
from rig_test_helpers import fixture
from studio_unified_review import create_unified_review


class UnifiedReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rig = fixture(self.root, animated=True)
        self.profile_path = self.root / 'profile.json'
        self.profile = {
            'schema_version': 1,
            'id': 'review-fixture',
            'layout': {'columns': 2, 'cell_width': 4, 'cell_height': 3},
            'states': [
                {'id': 'idle', 'frames': 2, 'durations': [80, 230], 'purpose': 'first review state'},
                {'id': 'turn', 'frames': 1, 'durations': [410], 'purpose': 'second review state'},
            ],
        }
        self.profile_path.write_text(json.dumps(self.profile), encoding='utf-8')
        self.atlas = self.root / 'atlas.png'
        Image.new('RGBA', (8, 6), (30, 90, 140, 255)).save(self.atlas)
        self.destination = self.root / 'bundle'

    def build(self, mapping=None, destination=None, profile_path=None, atlas=None):
        return create_unified_review(
            profile_path or self.profile_path, atlas or self.atlas, self.rig.root,
            mapping or {'idle': 'bend', 'turn': 'neutral'}, destination or self.destination,
        )

    def test_real_bundle_reopens_with_hashes_and_profile_timing(self):
        self.build()
        bundle = self.destination
        for name in ('atlas.png', 'profile.json', 'review.json'):
            self.assertTrue((bundle / name).is_file())
        self.assertTrue((bundle / 'rig').is_dir())
        self.assertTrue((bundle / 'review-ui').is_dir())
        metadata = json.loads((bundle / 'review.json').read_text(encoding='utf-8'))
        states = {state['state']: state for state in metadata['states']}
        self.assertEqual(states['idle']['clip'], 'bend')
        self.assertEqual(states['turn']['clip'], 'neutral')
        self.assertEqual(states['idle']['durations_ms'], [80, 230])
        self.assertEqual(states['turn']['durations_ms'], [410])
        self.assertEqual(metadata['state_status'], {'idle': 'pending', 'turn': 'pending'})
        for key, filename in (('atlas', 'atlas.png'), ('profile', 'profile.json')):
            relative = metadata['assets'][key]
            self.assertEqual(metadata['assets']['sha256'][key], hashlib.sha256((bundle / relative).read_bytes()).hexdigest())
            self.assertEqual((bundle / relative).name, filename)
        rig_path = bundle / metadata['assets']['rig']
        self.assertTrue(rig_path.is_dir())
        rig_entries = [(path.relative_to(rig_path).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest())
                       for path in sorted(rig_path.rglob('*')) if path.is_file()]
        digest = hashlib.sha256(json.dumps(rig_entries, separators=(',', ':')).encode()).hexdigest()
        self.assertEqual(metadata['assets']['sha256']['rig'], digest)

    def test_invalid_clip_mapping_and_out_of_bounds_crop_publish_nothing(self):
        for mapping in (
            {'idle': 'bend'},
            {'idle': 'missing', 'turn': 'neutral'},
        ):
            target = self.root / ('invalid-' + str(len(list(self.root.glob('invalid-*')))))
            with self.subTest(mapping=mapping):
                with self.assertRaises(RigError):
                    self.build(mapping, target)
                self.assertFalse(target.exists())

        oversized = dict(self.profile)
        oversized['layout'] = {'columns': 2, 'cell_width': 5, 'cell_height': 3}
        oversized_path = self.root / 'oversized-profile.json'
        oversized_path.write_text(json.dumps(oversized), encoding='utf-8')
        target = self.root / 'invalid-crop'
        with self.assertRaises(RigError):
            self.build(destination=target, profile_path=oversized_path)
        self.assertFalse(target.exists())

    def test_rig_symlink_is_rejected_without_copying_its_target(self):
        outside = self.root / 'private.txt'
        outside.write_text('outside rig data', encoding='utf-8')
        link = self.rig.root / 'extra.txt'
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest('symlinks unavailable')

        with self.assertRaisesRegex(RigError, 'symbolic links'):
            self.build()
        self.assertFalse(self.destination.exists())


if __name__ == '__main__':
    unittest.main()
