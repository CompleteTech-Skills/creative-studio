"""Local facial preview bundle contracts for the offline rig viewer."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
import wave
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from rig_errors import RigError
from rig_test_helpers import fixture


class FacialReviewBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rig = fixture(self.temp.name)
        self.mesh = self.rig.geometry.meshes[0]
        self.clip = next(iter(self.rig.clips.values()))
        self.destination = Path(self.temp.name) / 'review-ui'
        self.audio = Path(self.temp.name) / 'speech.wav'
        with wave.open(str(self.audio), 'wb') as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(8000)
            stream.writeframes(b'\x00\x00' * 800)

    def preview(self, **updates):
        value = {
            'clip_id': self.clip['id'],
            'duration': self.clip['duration'],
            'visemes': [{
                'start': 0.0,
                'end': min(0.05, self.clip['duration']),
                'mesh_id': self.mesh.id,
                'morph': next(iter(self.mesh.morphs)),
            }],
            'audio_path': self.audio,
        }
        value.update(updates)
        return value

    def create(self, preview):
        from rig_viewer import create_review_ui
        return create_review_ui(self.rig, self.destination, facial_preview=preview)

    def test_bundle_reopens_preview_metadata_and_checked_wav(self):
        from rig_viewer import review_ui_complete
        self.create(self.preview())

        metadata = json.loads((self.destination / 'review.json').read_text(encoding='utf-8'))
        facial = metadata['facial_preview']
        self.assertEqual(facial['clip_id'], self.clip['id'])
        self.assertEqual(facial['duration'], self.clip['duration'])
        self.assertEqual(facial['visemes'][0]['mesh_id'], self.mesh.id)
        self.assertEqual(facial['visemes'][0]['morph'], next(iter(self.mesh.morphs)))
        audio_info = facial['audio']
        self.assertEqual(audio_info['file'], 'facial-preview.wav')
        self.assertNotIn(str(self.audio), json.dumps(metadata))
        copied = self.destination / audio_info['file']
        with wave.open(str(copied), 'rb') as stream:
            self.assertEqual((stream.getnchannels(), stream.getsampwidth(), stream.getframerate()), (1, 2, 8000))
            self.assertEqual(stream.readframes(stream.getnframes()), b'\x00\x00' * 800)
        self.assertTrue(review_ui_complete(self.destination))

    def test_truncated_wav_is_rejected_before_bundle_creation(self):
        valid = self.audio.read_bytes()
        truncated_payload = valid[:-1]
        partial_frame = bytearray(valid + b'\x01')
        partial_frame[4:8] = struct.pack('<I', len(partial_frame) - 8)
        partial_frame[40:44] = struct.pack('<I', len(partial_frame) - 44)
        for invalid_bytes in (truncated_payload, partial_frame):
            with self.subTest(byte_count=len(invalid_bytes)):
                self.audio.write_bytes(invalid_bytes)
                with self.assertRaises(RigError):
                    self.create(self.preview())
                self.assertFalse(self.destination.exists())

    def test_unordered_or_invalid_viseme_interval_is_rejected_before_bundle_creation(self):
        for interval in (
            {'start': 0.1, 'end': 0.05},
            {'start': float('nan'), 'end': 0.2},
            {'start': 0.0, 'end': self.clip['duration'] + 1.0},
        ):
            with self.subTest(interval=interval):
                preview = self.preview(visemes=[dict(interval, mesh_id=self.mesh.id,
                                                      morph=next(iter(self.mesh.morphs)))])
                with self.assertRaises(RigError):
                    self.create(preview)
                self.assertFalse(self.destination.exists())

    def test_clip_and_mesh_morph_references_are_current_before_bundle_creation(self):
        invalid_previews = (
            self.preview(clip_id='stale-clip'),
            self.preview(duration=self.clip['duration'] + 0.1),
            self.preview(visemes=[{'start': 0.0, 'end': 0.05,
                                   'mesh_id': 'stale-mesh', 'morph': next(iter(self.mesh.morphs))}]),
            self.preview(visemes=[{'start': 0.0, 'end': 0.05,
                                   'mesh_id': self.mesh.id, 'morph': 'stale-morph'}]),
        )
        for preview in invalid_previews:
            with self.subTest(preview=preview):
                with self.assertRaises(RigError):
                    self.create(preview)
                self.assertFalse(self.destination.exists())

    def test_viseme_intervals_must_be_ordered(self):
        morph = next(iter(self.mesh.morphs))
        preview = self.preview(visemes=[
            {'start': 0.2, 'end': 0.3, 'mesh_id': self.mesh.id, 'morph': morph},
            {'start': 0.1, 'end': 0.15, 'mesh_id': self.mesh.id, 'morph': morph},
        ])
        with self.assertRaises(RigError):
            self.create(preview)
        self.assertFalse(self.destination.exists())

    def test_missing_referenced_audio_makes_bundle_incomplete_but_silent_bundle_stays_valid(self):
        from rig_viewer import create_review_ui, review_ui_complete
        create_review_ui(self.rig, self.destination)
        self.assertTrue(review_ui_complete(self.destination))
        metadata_path = self.destination / 'review.json'
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        metadata['facial_preview'] = {'audio': {'file': 'facial-preview.wav'}}
        metadata_path.write_text(json.dumps(metadata), encoding='utf-8')
        self.assertFalse(review_ui_complete(self.destination))


if __name__ == '__main__':
    unittest.main()
