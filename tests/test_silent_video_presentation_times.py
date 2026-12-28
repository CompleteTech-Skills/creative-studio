"""Presentation-order checks using synthetic probe records, without media tools."""
import json
import unittest
from unittest.mock import patch

import test_silent_video_duration as duration


class PresentationTimes(unittest.TestCase):
    setUp = duration.DurationInVerifier.setUp
    verify = duration.DurationInVerifier.verify

    def test_interior_changes_are_rejected_with_correct_endpoints(self):
        good = [0, 512, 1024, 1536, 2048, 2560]
        cases = {
            'duplicate': [0, 512, 512, 1536, 2048, 2560],
            'swap': [0, 512, 1536, 1024, 2048, 2560],
            'shift': [0, 512, 1026, 1536, 2048, 2560],
        }
        self.assertTrue(self.verify('24', 6, '0.250000', stamps=good)['verified'])
        for name, stamps in cases.items():
            with self.subTest(change=name):
                self.assertEqual((len(stamps), stamps[0], stamps[-1]), (6, good[0], good[-1]))
                with self.assertRaisesRegex(ValueError, 'presentation timestamp'):
                    self.verify('24', 6, '0.250000', stamps=stamps)

    def test_invalid_timestamp_fields_and_enumeration_length(self):
        good = [0, 512, 1024, 1536, 2048, 2560]
        for value in (True, False, 1024.5, '1024.5', None):
            stamps = good.copy()
            stamps[2] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'frame timestamp'):
                self.verify('24', 6, '0.250000', stamps=stamps)
        for stamps in (good[:-2] + good[-1:], good[:-1] + [2304, good[-1]]):
            with self.subTest(stamps=stamps), self.assertRaisesRegex(ValueError, 'enumeration mismatch'):
                self.verify('24', 6, '0.250000', stamps=stamps)

        # The fixture normally supplies the field for every frame; remove just
        # one member from the synthetic timeline before it is serialized.
        dumps = json.dumps
        def omit_timestamp(value, *args, **kwargs):
            if isinstance(value, dict) and set(value) == {'frames'}:
                del value['frames'][2]['best_effort_timestamp']
            return dumps(value, *args, **kwargs)
        with patch('test_silent_video_duration.json.dumps', side_effect=omit_timestamp):
            with self.assertRaisesRegex(ValueError, 'malformed frame timestamp evidence'):
                self.verify('24', 6, '0.250000', stamps=good)

    def test_fractional_webm_and_mp4_one_tick_boundary(self):
        stamps = [0, 42, 83, 125, 167, 209]
        self.assertEqual([b-a for a, b in zip(stamps, stamps[1:])], [42, 41, 42, 42, 42])
        self.assertTrue(self.verify('24000/1001', 6, '0.250250', profile='vp9-webm',
                                    stamps=stamps)['verified'])
        good = [0, 512, 1024, 1536, 2048, 2560]
        for offset, accepted in ((-1, True), (1, True), (-2, False), (2, False)):
            stamps = good.copy()
            stamps[2] += offset
            with self.subTest(offset=offset):
                if accepted:
                    self.assertTrue(self.verify('24', 6, '0.250000', stamps=stamps)['verified'])
                else:
                    with self.assertRaisesRegex(ValueError, 'presentation timestamp'):
                        self.verify('24', 6, '0.250000', stamps=stamps)

    def test_good_receipt_cannot_waive_bad_interior_timeline(self):
        good = [0, 512, 1024, 1536, 2048, 2560]
        receipt = self.verify('24', 6, '0.250000', stamps=good)
        self.assertTrue(receipt['verified'])
        self.assertEqual(self.verify('24', 6, '0.250000', stamps=good, previous_receipt=receipt), receipt)
        bad = [0, 512, 1026, 1536, 2048, 2560]
        with self.assertRaisesRegex(ValueError, 'presentation timestamp'):
            self.verify('24', 6, '0.250000', stamps=bad, previous_receipt=receipt)


if __name__ == '__main__':
    unittest.main()
