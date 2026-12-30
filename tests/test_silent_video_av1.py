"""AV1 profile admission and real WebM round-trip checks."""
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video as video


def av1_available():
    if not (shutil.which('ffmpeg') and shutil.which('ffprobe') and
            video.secure_publication_supported()):
        return False
    report = video.capabilities()
    return (report.get('status') == 'available' and
            report.get('profiles', {}).get('webm-av1-sdr', {}).get('status') == 'supported')


MEDIA_AVAILABLE = bool(shutil.which('ffmpeg') and shutil.which('ffprobe') and
                       video.secure_publication_supported())
AV1_AVAILABLE = av1_available()
if os.environ.get('HATCH_SILENT_MEDIA_TEST') == '1' and not MEDIA_AVAILABLE:
    raise RuntimeError('HATCH_SILENT_MEDIA_TEST requires real FFmpeg and ffprobe')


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


@unittest.skipUnless(AV1_AVAILABLE, 'libaom AV1 WebM capability unavailable')
class SilentAv1Native(core.SilentContracts):
    def probe(self, path):
        result = subprocess.run([shutil.which('ffprobe'), '-v', 'error',
                                 '-show_streams', '-show_format', '-count_frames',
                                 '-of', 'json', str(path)], capture_output=True,
                                timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
        return json.loads(result.stdout)

    def test_fractional_rate_frames_round_trip_with_libaom(self):
        source = video.build_source(self.root, self.paths,
                                    fps={'numerator': 30000, 'denominator': 1001},
                                    origin='synthetic')
        request = video.make_request(source, profile='webm-av1-sdr')
        output = self.root / 'silent-av1.webm'
        receipt = video.encode(request, self.root, output)
        self.assertIs(receipt['verified'], True)
        self.assertEqual(receipt['audio_stream_count'], 0)
        probed = self.probe(output)
        self.assertEqual(len(probed['streams']), 1)
        stream = probed['streams'][0]
        self.assertEqual((stream['codec_type'], stream['codec_name'], stream['pix_fmt']),
                         ('video', 'av1', 'yuv420p'))
        self.assertEqual(int(stream['nb_read_frames']), len(self.paths))
        self.assertEqual(Fraction(stream['avg_frame_rate']), Fraction(30000, 1001))
        verified = video.verify_export(output, request, root=self.root)
        self.assertIs(verified['verified'], True)
        self.assertEqual(verified['frame_count'], len(self.paths))

    def test_vp9_webm_is_rejected_when_request_claims_av1(self):
        vp9_request = video.make_request(self.source, profile='vp9-webm')
        output = self.root / 'mislabeled-av1.webm'
        video.encode(vp9_request, self.root, output)
        av1_request = video.make_request(self.source, profile='webm-av1-sdr')
        with self.assertRaisesRegex(ValueError, 'encoded codec'):
            video.verify_export(output, av1_request, root=self.root)

    def test_av1_webm_with_extra_audio_is_rejected(self):
        output = self.root / 'with-audio.webm'
        result = subprocess.run([
            shutil.which('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
            '-f', 'lavfi', '-i', 'color=c=blue:s=64x48:r=24',
            '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-frames:v', '6',
            '-map', '0:v:0', '-map', '1:a:0', '-shortest',
            '-c:v', 'libaom-av1', '-crf', '30',
            '-b:v', '0', '-pix_fmt', 'yuv420p', '-c:a', 'libopus', str(output)],
            capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
        request = video.make_request(self.source, profile='webm-av1-sdr')
        with self.assertRaisesRegex(ValueError, 'exactly one video stream') as refusal:
            video.verify_export(output, request)
        self.assertEqual(refusal.exception.evidence['audio_stream_count'], 1)


if __name__ == '__main__':
    unittest.main()
