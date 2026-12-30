"""Exercise the real image-master owner's synchronous reservation lifetime."""
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuity_capabilities import CapabilityRefusal
from continuity_capability_owners import ImageMastersOwner


class ImageMasterReservationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'evidence').mkdir()
        self.paths = [self.root / 'first.png', self.root / 'second.png']
        for path, color in zip(self.paths, ('red', 'blue')):
            Image.new('RGB', (8, 8), color).save(path)
        self.originals = [path.read_bytes() for path in self.paths]
        self.owner = ImageMastersOwner(self.root, [path.name for path in self.paths], 'evidence')
        self.check = {
            'inputs': self.owner.images,
            'resources': {'memory_bytes': 256 * 1024 * 1024, 'disk_bytes': 8 * 1024 * 1024},
        }

    def assert_partial_decode(self, result):
        self.assertEqual(result['outcome'], 'partial')
        self.assertEqual(result['verified_fields'], ['image-masters'])
        measurements = result['measurements']
        self.assertEqual(measurements['decoded_pixels'], 128)
        self.assertEqual([record['source'] for record in measurements['image_masters']], self.owner.images)
        self.assertFalse(measurements['video_exported'])
        self.assertFalse(measurements['audio_inspected'])

    def assert_fresh_execution(self):
        with self.owner.reserve(self.check):
            self.assert_partial_decode(self.owner.execute(self.check))
        self.assertEqual([path.read_bytes() for path in self.paths], self.originals)

    def test_missing_binding_and_nested_reservation_release_ownership(self):
        incomplete = {**self.check, 'inputs': self.check['inputs'][:1]}
        with self.assertRaises(CapabilityRefusal) as refusal:
            with self.owner.reserve(incomplete):
                self.fail('incomplete binding was admitted')
        self.assertEqual(refusal.exception.code, 'CONTINUITY_CAPABILITY_SOURCE')
        self.assertEqual(refusal.exception.gate, 'canonical-reference')
        self.assertEqual(refusal.exception.message, 'Every original master must be bound')
        self.assert_fresh_execution()

        with self.owner.reserve(self.check):
            with self.assertRaises(CapabilityRefusal) as refusal:
                with self.owner.reserve(self.check):
                    self.fail('nested reservation was admitted')
            self.assertEqual(refusal.exception.code, 'CONTINUITY_CAPABILITY_OWNERSHIP')
            self.assertEqual(refusal.exception.gate, 'ownership')
            self.assertEqual(refusal.exception.message, 'Image inspection already active')
            self.assert_partial_decode(self.owner.execute(self.check))
        self.assert_fresh_execution()

    def test_changed_master_is_refused_on_normal_exit_after_decode(self):
        try:
            with self.assertRaises(CapabilityRefusal) as refusal:
                with self.owner.reserve(self.check):
                    self.assert_partial_decode(self.owner.execute(self.check))
                    Image.new('RGB', (8, 8), 'green').save(self.paths[1])
            self.assertEqual(refusal.exception.code, 'CONTINUITY_HASH')
            self.assertEqual(refusal.exception.gate, 'integrity')
        finally:
            self.paths[1].write_bytes(self.originals[1])
        self.assert_fresh_execution()


if __name__ == '__main__':
    unittest.main()
