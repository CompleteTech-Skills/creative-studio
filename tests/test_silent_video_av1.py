"""AV1 profile admission and real WebM round-trip checks."""
from pathlib import Path
import shutil
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video as video


sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_silent_video as core


class SilentAv1Capability(core.SilentContracts):
    def test_av1_capability_is_supported_or_explicitly_unsupported(self):
        report = video.capabilities()
        if not (shutil.which('ffmpeg') and shutil.which('ffprobe')):
            self.assertEqual(report['status'], 'unavailable')
            self.assertTrue(report.get('reason'))
            return
        self.assertEqual(report['status'], 'available')
        self.assertIn('webm-av1-sdr', report['profiles'])
        capability = report['profiles']['webm-av1-sdr']
        self.assertIn(capability['status'], ('supported', 'unsupported'))
        if capability['status'] == 'unsupported':
            request = video.make_request(self.source, profile='webm-av1-sdr')
            destination = self.root / 'unsupported.webm'
            with self.assertRaisesRegex(ValueError, 'unavailable/unsupported'):
                video.encode(request, self.root, destination)
            self.assertFalse(destination.exists())


    def test_native_av1_cases_live_in_optional_native_suite(self):
        optional = Path(__file__).resolve().parent / 'optional'
        native_modules = list(optional.glob('test_silent_video*native.py'))
        self.assertIn(optional / 'test_silent_video_av1_native.py', native_modules)
        self.assertFalse(hasattr(sys.modules[__name__], 'SilentAv1Native'))
        native_source = (optional / 'test_silent_video_av1_native.py').read_text(encoding='utf-8')
        self.assertIn('class SilentAv1Native', native_source)


if __name__ == '__main__':
    unittest.main()
