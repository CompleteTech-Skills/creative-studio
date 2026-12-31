import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video_checkpoint as checkpoint


def source():
    return {
        'schema_version': 1, 'kind': 'silent-frame-source', 'origin': 'synthetic',
        'format': 'png', 'precision': 8, 'alpha': 'opaque', 'color': 'untagged-sdr',
        'width': 2, 'height': 2, 'fps': {'numerator': 24, 'denominator': 1},
        'frames': [
            {'index': 0, 'path': 'frame-000.png', 'sha256': 'a' * 64, 'bytes': 12},
            {'index': 1, 'path': 'frame-001.png', 'sha256': 'b' * 64, 'bytes': 12},
        ],
    }


def reordered_source():
    result = source()
    first, second = result['frames']
    result['frames'] = [dict(second, index=0), dict(first, index=1)]
    return result


def identity(src=None, encoder=None, render=None, timeline=None):
    return checkpoint.identity_for(
        {'schema_version': 1, 'kind': 'silent-video-request', 'source': src or source(),
         'profile': 'h264-mp4', 'audio': {'policy': 'forbidden'},
         'limits': {'timeout_seconds': 20, 'max_output_bytes': 8192, 'max_log_bytes': 2048}},
        src or source(), render_identity=render or {'manifest_sha256': 'c' * 64},
        timeline_identity=timeline or {'fps': [24, 1], 'start_frame': 0},
        encoder_evidence=encoder or {'version_output': 'ffmpeg version synthetic-1',
                                     'encoder': 'libx264', 'build_configuration': 'synthetic'},
    )


class SilentVideoCheckpointTests(unittest.TestCase):
    def test_module_loads_without_repository_root_on_sys_path(self):
        result = subprocess.run(
            [sys.executable, '-I', '-c',
             'import runpy, sys; runpy.run_path(sys.argv[1], run_name="import_probe")',
             str(Path(__file__).resolve())],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_identity_binds_order_hashes_render_timeline_profile_and_encoder(self):
        base = identity()
        variants = [
            identity(src=reordered_source()),
            identity(src=source() | {'frames': [source()['frames'][0],
                source()['frames'][1] | {'sha256': 'd' * 64}]}),
            identity(render={'manifest_sha256': 'e' * 64}),
            identity(timeline={'fps': [30, 1], 'start_frame': 0}),
            identity(encoder={'version_output': 'ffmpeg version synthetic-2',
                              'encoder': 'libx264', 'build_configuration': 'synthetic'}),
        ]
        for changed in variants:
            with self.subTest(changed=changed):
                self.assertNotEqual(base, changed)

    def test_malformed_identity_inputs_are_rejected(self):
        broken = source()
        broken['frames'][0]['sha256'] = 'not-a-hash'
        with self.assertRaises(ValueError):
            identity(src=broken)
        with self.assertRaises(ValueError):
            identity(encoder={'version_output': '', 'encoder': 'libx264'})

    def test_lifecycle_transitions_are_explicit_and_cancellation_persists(self):
        record = checkpoint.new_checkpoint(identity())
        record = checkpoint.transition(record, 'validating')
        record = checkpoint.transition(record, 'preparing')
        record = checkpoint.transition(record, 'encoding')
        cancelled = checkpoint.transition(record, 'cancelled', error='cancelled by caller')
        self.assertEqual(cancelled['status'], 'cancelled')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.json'
            checkpoint.save_checkpoint(path, cancelled)
            self.assertEqual(checkpoint.inspect_checkpoint(path, identity())['decision'], 'cancelled')
        with self.assertRaises(ValueError):
            checkpoint.transition(cancelled, 'completed')
        with self.assertRaises(ValueError):
            checkpoint.transition(cancelled, 'validating')

    def test_interrupted_update_reload_is_resumable_but_partial_movie_never_appended(self):
        record = checkpoint.new_checkpoint(identity())
        record = checkpoint.transition(record, 'validating')
        record = checkpoint.transition(record, 'preparing')
        record = checkpoint.transition(record, 'encoding')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.json'
            checkpoint.save_checkpoint(path, record)
            decision = checkpoint.inspect_checkpoint(path, identity())
        self.assertEqual(decision['decision'], 'interrupted')
        self.assertFalse(decision['append_partial_movie'])

    def test_stale_frame_order_and_changed_encoder_are_rejected_on_reload(self):
        record = checkpoint.new_checkpoint(identity())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.json'
            checkpoint.save_checkpoint(path, record)
            for changed in (identity(src=reordered_source()),
                            identity(encoder={'version_output': 'ffmpeg version synthetic-2',
                                              'encoder': 'libx264', 'build_configuration': 'synthetic'})):
                result = checkpoint.inspect_checkpoint(path, changed)
                self.assertEqual(result['decision'], 'stale')
                self.assertFalse(result['append_partial_movie'])

    def test_blocked_reload_is_reported_without_claiming_success(self):
        record = checkpoint.new_checkpoint(identity())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.json'
            checkpoint.save_checkpoint(path, record)
            result = checkpoint.inspect_checkpoint(path, identity(), blocked_reason='encoder unavailable')
        self.assertEqual(result['decision'], 'blocked')

    def test_completed_checkpoint_requires_receipt_revalidation(self):
        record = checkpoint.new_checkpoint(identity())
        for status in ('validating', 'preparing', 'encoding', 'verifying', 'finalizing'):
            record = checkpoint.transition(record, status)
        record = checkpoint.transition(record, 'completed', artifact_sha256='f' * 64)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.json'
            artifact = Path(temp) / 'video.mp4'
            artifact.write_bytes(b'synthetic artifact')
            checkpoint.save_checkpoint(path, record)
            unchecked = checkpoint.inspect_checkpoint(path, identity(), artifact_path=artifact)
            rejected = checkpoint.inspect_checkpoint(path, identity(), artifact_path=artifact,
                                                       receipt_validator=lambda *_: False)
            accepted = checkpoint.inspect_checkpoint(path, identity(), artifact_path=artifact,
                                                       receipt_validator=lambda *_: True)
        self.assertEqual(unchecked['decision'], 'revalidate-completion')
        self.assertEqual(rejected['decision'], 'revalidate-completion')
        self.assertEqual(accepted['decision'], 'completed')

    def test_malformed_records_are_invalid(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.json'
            path.write_text('{broken', encoding='utf-8')
            result = checkpoint.inspect_checkpoint(path, identity())
        self.assertEqual(result['decision'], 'invalid')

    def test_structurally_malformed_record_is_invalid(self):
        record = checkpoint.new_checkpoint(identity())
        record['identity']['components']['frames'] = [None]
        record['identity']['identity_sha256'] = checkpoint._hash(record['identity']['components'])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.json'
            path.write_text(json.dumps(record), encoding='utf-8')
            result = checkpoint.inspect_checkpoint(path, identity())
        self.assertEqual(result['decision'], 'invalid')

    def test_malformed_lifecycle_fields_are_invalid_on_reload(self):
        record = checkpoint.new_checkpoint(identity())
        malformed = []

        bad_digest = copy.deepcopy(record)
        bad_digest['status'] = 'completed'
        bad_digest['artifact_sha256'] = 'not-a-hash'
        malformed.append(bad_digest)

        hash_before_completion = copy.deepcopy(record)
        hash_before_completion['artifact_sha256'] = 'f' * 64
        malformed.append(hash_before_completion)

        oversized_error = copy.deepcopy(record)
        oversized_error['error'] = 'x' * 4097
        malformed.append(oversized_error)

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.json'
            for value in malformed:
                with self.subTest(value=value):
                    path.write_text(json.dumps(value), encoding='utf-8')
                    result = checkpoint.inspect_checkpoint(path, identity())
                    self.assertEqual(result['decision'], 'invalid')

    def test_failed_atomic_write_preserves_previous_checkpoint(self):
        record = checkpoint.new_checkpoint(identity())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'checkpoint.json'
            checkpoint.save_checkpoint(path, record)
            before = path.read_bytes()
            updated = checkpoint.transition(record, 'validating')
            with mock.patch.object(checkpoint, 'atomic_json', side_effect=OSError('synthetic write failure')):
                with self.assertRaises(OSError):
                    checkpoint.save_checkpoint(path, updated)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), record)


if __name__ == '__main__':
    unittest.main()
