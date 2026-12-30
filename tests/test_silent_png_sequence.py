"""Acceptance tests for byte-preserving silent PNG sequence publication."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video as video
import silent_png_sequence as sequence


class SilentPngSequenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='silent-png-sequence-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'source'
        self.root.mkdir()
        self.destination = Path(self.temp.name) / 'published'
        self.paths = []
        self.bytes = []
        for index, color in enumerate(((11, 29, 47), (71, 89, 107), (131, 149, 167))):
            name = f'input/frame-{index:02d}.png'
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            image = Image.new('RGB', (32, 24), color)
            image.paste((240, 180, 20), (index * 5, 5, index * 5 + 7, 14))
            image.save(path, optimize=False)
            self.paths.append(name)
            self.bytes.append(path.read_bytes())
        self.source = video.build_source(
            self.root, self.paths, {'numerator': 30000, 'denominator': 1001}, 'synthetic')

    def publish(self):
        return sequence.publish_sequence(self.root, self.source, self.destination)

    def test_path_stage_writes_and_verifies_frames_inside_frames_directory(self):
        stage = Path(self.temp.name) / 'plain-path-stage'
        stage.mkdir()
        records = sequence._validated_records(self.root, self.source)
        manifest = sequence._manifest(self.source, records)

        sequence._write_stage(self.root, self.source, stage, records, manifest)

        self.assertEqual(sorted(path.name for path in (stage / 'frames').iterdir()),
                         ['000000.png', '000001.png', '000002.png'])
        for index, original in enumerate(self.bytes):
            self.assertEqual((stage / 'frames' / f'{index:06d}.png').read_bytes(), original)
        self.assertEqual(json.loads((stage / 'manifest.json').read_text()), manifest)

    def test_copies_original_bytes_and_writes_deterministic_manifest(self):
        manifest = self.publish()
        self.assertEqual(sorted(p.name for p in (self.destination / 'frames').iterdir()),
                         ['000000.png', '000001.png', '000002.png'])
        for index, original in enumerate(self.bytes):
            copied = (self.destination / 'frames' / f'{index:06d}.png').read_bytes()
            self.assertEqual(copied, original)
            with Image.open(self.destination / 'frames' / f'{index:06d}.png') as image:
                image.load()
                with Image.open(self.root / self.paths[index]) as source_image:
                    self.assertEqual(list(image.getdata()), list(source_image.getdata()))
        manifest_path = self.destination / 'manifest.json'
        self.assertEqual(json.loads(manifest_path.read_text()), manifest)
        self.assertEqual(manifest['fps'], self.source['fps'])
        self.assertEqual(manifest['origin'], 'synthetic')
        self.assertEqual(manifest['frames'][2]['time'], {'numerator': 1001, 'denominator': 15000})
        self.assertEqual(manifest['source_sha256'], hashlib.sha256(
            json.dumps(self.source, sort_keys=True, separators=(',', ':')).encode()).hexdigest())
        self.assertEqual([row['index'] for row in manifest['frames']], [0, 1, 2])
        for index, row in enumerate(manifest['frames']):
            self.assertEqual(row['source_path'], self.paths[index])
            self.assertEqual(row['sha256'], hashlib.sha256(self.bytes[index]).hexdigest())
            self.assertEqual(row['bytes'], len(self.bytes[index]))
        first = manifest_path.read_bytes()
        self.destination.rename(self.destination.with_name('first'))
        self.destination = Path(self.temp.name) / 'published'
        self.publish()
        self.assertEqual(first, (self.destination / 'manifest.json').read_bytes())

    def test_stale_source_is_rejected_without_publication(self):
        (self.root / self.paths[1]).write_bytes(self.bytes[0])
        with self.assertRaises(ValueError):
            self.publish()
        self.assertFalse(self.destination.exists())

    def test_partial_copy_failure_leaves_no_published_destination(self):
        original = sequence._write_bytes
        calls = 0

        def fail_after_one(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError('injected copy interruption')
            return original(*args, **kwargs)

        with patch.object(sequence, '_write_bytes', side_effect=fail_after_one):
            with self.assertRaises((OSError, ValueError)):
                self.publish()
        self.assertFalse(self.destination.exists())
        stages = list(Path(self.temp.name).glob('.silent-png-*'))
        self.assertTrue(stages)
        self.assertTrue(all(not list(stage.iterdir()) for stage in stages))

    def test_reopen_rejects_swapped_frames(self):
        original = sequence._write_bytes
        copied = 0

        def swap(directory, destination, payload):
            nonlocal copied
            copied += 1
            if copied == 1:
                payload = self.bytes[1]
            elif copied == 2:
                payload = self.bytes[0]
            return original(directory, destination, payload)

        with patch.object(sequence, '_write_bytes', side_effect=swap):
            with self.assertRaisesRegex(ValueError, 'staged PNG verification failed'):
                self.publish()
        self.assertFalse(self.destination.exists())

    def test_occupied_destination_is_preserved(self):
        self.destination.mkdir()
        marker = self.destination / 'owner.txt'
        marker.write_text('keep')
        with self.assertRaises((FileExistsError, ValueError)):
            self.publish()
        self.assertEqual(marker.read_text(), 'keep')
        self.assertEqual(list(self.destination.iterdir()), [marker])


if __name__ == '__main__':
    unittest.main()
