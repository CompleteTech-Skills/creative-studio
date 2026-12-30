"""Offline acceptance checks for Director capability snapshot expiry."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import director_capabilities as cap
from rig_errors import RigError, object_hash


class AdmissionExpiryTests(unittest.TestCase):
    def test_expiration_without_secure_receipt_reads(self):
        with patch.object(os, 'supports_dir_fd', set()):
            self.test_expiration_boundary_offsets_and_digest_binding()

    def test_expiration_boundary_offsets_and_digest_binding(self):
        now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
        expires = now + timedelta(seconds=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            limits = deepcopy(cap.LIMITS)
            receipt = dict(operation='codec.h264', execution_verified=True,
                           status='available', policy_limits=limits,
                           version='offline-expiry-fixture', payloads=[])
            raw = (json.dumps(receipt, sort_keys=True) + '\n').encode()
            (root / 'receipt.json').write_bytes(raw)
            evidence = dict(artifact_id='expiry-fixture', kind='test-evidence',
                            schema_version=1, semantic_version='1.0.0',
                            path='receipt.json', sha256=hashlib.sha256(raw).hexdigest(),
                            byte_size=len(raw), media_type='application/json',
                            provenance_ref=None, fixture=True, dependencies=[])

            def snapshot(expiry):
                value = dict(capabilities=[dict(operation='codec.h264',
                            version='offline-expiry-fixture', status='available',
                            limits=limits, probe_evidence=[evidence],
                            execution_verified=True)], expires_at=expiry.isoformat())
                value['digest'] = object_hash(value)
                return value

            def admit(value, at=now):
                return cap.assert_admission(value, ['codec.h264'], evidence_root=root, now=at)

            just_after_now = snapshot(expires)
            offset_now = now.astimezone(timezone(timedelta(hours=5, minutes=30)))
            for at in (now, offset_now):
                with self.subTest(at=at):
                    if hasattr(os, 'O_NOFOLLOW') and os.open in os.supports_dir_fd:
                        admit(just_after_now, at)
                    else:
                        with self.assertRaises(RigError) as failure:
                            admit(just_after_now, at)
                        self.assertEqual(failure.exception.report['code'], 'DIRECTOR_PLATFORM')

            for at in (expires, expires + timedelta(microseconds=1)):
                with self.subTest(at=at), self.assertRaises(RigError) as failure:
                    admit(just_after_now, at)
                self.assertEqual(failure.exception.report['code'],
                                 'DIRECTOR_CAPABILITY_EXPIRED')

            changed_expiry_stale_digest = deepcopy(just_after_now)
            changed_expiry_stale_digest['expires_at'] = (expires + timedelta(seconds=1)).isoformat()
            with self.assertRaises(RigError) as failure:
                admit(changed_expiry_stale_digest, now)
            self.assertEqual(failure.exception.report['code'], 'DIRECTOR_CAPABILITY_HASH')


if __name__ == '__main__':
    unittest.main()
