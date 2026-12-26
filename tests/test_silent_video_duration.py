"""Movie length check of the silent verifier, without a real FFmpeg.

RECORDED holds lengths that real ffprobe versions printed for movies written by
real FFmpeg versions. Everything else is arithmetic on synthetic probe records;
the optional native suite exports and verifies actual movies.
"""
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video as video

# Written by, read by, frame rate, frames, stream time base, printed length.
RECORDED = [
    ('7.0.2', '9.1', '24', 8, '1/12288', '0.333333'),
    ('8.1.2', '9.1', '24', 8, '1/12288', '0.333008'),
    ('9.1', '9.1', '24', 5, '1/12288', '0.208008'),
    ('9.1', '9.1', '24', 8, '1/12288', '0.333008'),
    ('9.1', '9.1', '30', 4, '1/15360', '0.133008'),
    ('9.1', '9.1', '30', 5, '1/15360', '0.166016'),
    ('9.1', '9.1', '90', 8, '1/11520', '0.088021'),
    ('9.1', '9.1', '120', 5, '1/15360', '0.041016'),
    ('8.1.2', '9.1', '30000/1001', 6, '1/30000', '0.200000'),
    ('9.1', '9.1', '30000/1001', 6, '1/30000', '0.200200'),
    # Before 6.0 ffprobe prints the length from the movie header, rounded up.
    ('6.1.1', '4.4.2', '24', 8, '1/12288', '0.334000'),
    ('6.1.1', '4.4.2', '120', 4, '1/15360', '0.034000'),
]
RATES = [Fraction(rate) for rate in (
    1, '15/2', 12, '24000/1001', 24, 25, '30000/1001', 30, '97/3', 48, 50,
    '60000/1001', 60, 90, 100, '120000/1001', 120)]
COUNTS = [*range(1, 61), 241, 242, 1000, 17999, video.MAX_FRAMES]


def mp4_tick(fps):
    """The time base FFmpeg's MP4 writer derives from a frame rate."""
    scale = fps.numerator
    while scale < 10000:
        scale *= 2
    return Fraction(1, scale)


def printed(seconds):
    """ffprobe prints microseconds."""
    return Fraction('%.6f' % seconds)


def whole_milliseconds(seconds):
    return [Fraction(rounding(seconds*1000), 1000) for rounding in (math.floor, math.ceil, round)]


class DurationArithmetic(unittest.TestCase):
    def test_lengths_printed_by_real_ffmpeg_versions(self):
        for written, read, rate, count, tick, length in RECORDED:
            fps = Fraction(rate)
            def matches(frames):
                return video._presentation_duration_matches(
                    Fraction(length), frames, fps, Fraction(tick), 'mp4', Fraction(1, 1000))
            with self.subTest(written=written, read=read, fps=rate, frames=count):
                self.assertTrue(matches(count))
                self.assertFalse(matches(count-1))
                self.assertFalse(matches(count+1))

    def test_every_rate_accepts_rounding_and_refuses_a_whole_frame(self):
        for fps in RATES:
            tick = mp4_tick(fps)
            for count in COUNTS:
                for actual in (count-1, count, count+1):
                    exact = actual/fps
                    for stored in (exact, *whole_milliseconds(exact)):
                        # ffprobe also rounds the stored length to a stream tick.
                        for shown in (stored, round(stored/tick)*tick):
                            accepted = video._presentation_duration_matches(
                                printed(shown), count, fps, tick, 'mp4', Fraction(1, 1000))
                            if accepted != (actual == count):
                                self.fail('%s fps, %d frames expected, length of %d shown as %s: %s' % (
                                    fps, count, actual, printed(shown), accepted))

    def test_matroska_keeps_its_two_millisecond_ticks(self):
        tick = Fraction(1, 1000)
        for fps in RATES:
            for count in (1, 2, 3, 8, 242):
                exact = count/fps
                for offset, expected in ((0, True), (2, True), (Fraction(21, 10), False), (3, False)):
                    for sign in (1, -1):
                        with self.subTest(fps=fps, frames=count, milliseconds=sign*offset):
                            self.assertIs(video._presentation_duration_matches(
                                exact + sign*offset*tick, count, fps, tick, 'webm'), expected)

    def test_mp4_compares_each_adjacent_clock_value_with_two_ticks(self):
        fps, tick = Fraction(24), Fraction(1, 12288)
        for boundary, sign in ((Fraction(333, 1000), -1), (Fraction(334, 1000), 1)):
            for excess, expected in ((0, True), (Fraction(1, 10**6), False)):
                with self.subTest(sign=sign, excess=excess):
                    self.assertIs(video._presentation_duration_matches(
                        boundary + sign*(2*tick+excess), 8, fps, tick, 'mp4', Fraction(1, 1000)), expected)

    def test_exact_millisecond_has_no_extra_rounding_allowance(self):
        fps, tick = Fraction(25), Fraction(1, 12800)
        exact = Fraction(1, 5)
        for sign in (-1, 1):
            for offset, expected in ((2*tick, True), (2*tick + Fraction(1, 10**6), False),
                                     (Fraction(1, 1000), False)):
                with self.subTest(sign=sign, offset=offset):
                    self.assertIs(video._presentation_duration_matches(
                        exact + sign*offset, 5, fps, tick, 'mp4', Fraction(1, 1000)), expected)

    def test_fine_movie_clock_refuses_a_millisecond_cut(self):
        fps, tick = Fraction(120), Fraction(1, 24000)
        exact = Fraction(5, 120)
        for scale in (1000, 24000, 48000):
            with self.subTest(scale=scale):
                self.assertTrue(video._presentation_duration_matches(
                    exact, 5, fps, tick, 'mp4', Fraction(1, scale)))
                self.assertEqual(video._presentation_duration_matches(
                    Fraction(41, 1000), 5, fps, tick, 'mp4', Fraction(1, scale)), scale == 1000)

    def test_movie_clock_box_versions_and_invalid_boxes(self):
        def box(kind, body, extended=False):
            size = len(body) + (16 if extended else 8)
            return ((1).to_bytes(4, 'big') + kind + size.to_bytes(8, 'big') if extended
                    else size.to_bytes(4, 'big') + kind) + body
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'movie.mp4'
            for version in (0, 1):
                body = bytes([version]) + bytes(11 if version == 0 else 19) + (24000).to_bytes(4, 'big')
                mvhd = box(b'mvhd', body, extended=bool(version))
                path.write_bytes(box(b'free', b'data') + box(b'moov', mvhd))
                self.assertEqual(video._mp4_movie_tick(path), Fraction(1, 24000))
                path.write_bytes(box(b'moov', mvhd + mvhd))
                self.assertIsNone(video._mp4_movie_tick(path))
            for data in (b'', box(b'moov', b'bad'), box(b'moov', box(b'mvhd', bytes(16))),
                         b'\x00\x00\x00\x20moov'):
                path.write_bytes(data)
                self.assertIsNone(video._mp4_movie_tick(path))

    def test_coarse_clock_does_not_hide_a_whole_frame(self):
        # Another writer may count one tick per frame. Two ticks are then two frames.
        for container in ('mp4', 'webm'):
            for fps in RATES:
                for count in (1, 2, 3, 24):
                    for actual in (count-1, count, count+1, count+2):
                        with self.subTest(container=container, fps=fps, frames=count, shown=actual):
                            self.assertIs(video._presentation_duration_matches(
                                actual/fps, count, fps, 1/fps, container), actual == count)


class DurationInVerifier(unittest.TestCase):
    """The same rule through verify_export, with synthetic probe transcripts."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='silent-duration-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.names = []
        for index in range(5):
            self.names.append('%d.png' % index)
            Image.new('RGB', (64, 48), (index*40, 60, 90)).save(self.root/self.names[-1])
        self.artifact = self.root/'synthetic.bin'
        self.artifact.write_bytes(b'synthetic fixture; not media')

    def verify(self, fps, count, length, *, profile='h264-mp4', counted=None, stamps=None):
        fps = Fraction(fps)
        source = video.build_source(self.root, self.names[:count],
                                    {'numerator': fps.numerator, 'denominator': fps.denominator})
        request = video.make_request(source, profile)
        settings = video.PROFILES[profile]
        tick = mp4_tick(fps) if settings['container'] == 'mp4' else Fraction(1, 1000)
        counted = count if counted is None else counted
        if stamps is None:
            stamps = [round(index/fps/tick) for index in range(counted)]
        probe = {'streams': [{'codec_type': 'video', 'codec_name': settings['codec'],
            'pix_fmt': 'yuv420p', 'width': 64, 'height': 48, 'nb_read_frames': str(counted),
            'sample_aspect_ratio': '1:1', 'display_aspect_ratio': '4:3',
            'avg_frame_rate': '%d/%d' % (fps.numerator, fps.denominator),
            'time_base': '%d/%d' % (tick.numerator, tick.denominator)}],
            'format': {'format_name': settings['container'], 'duration': length}}
        timeline = {'frames': [{'best_effort_timestamp': stamp} for stamp in stamps]}
        records = [dict(command=['synthetic-'+stage], exit_status=0, stdout=stdout, stderr='')
                   for stage, stdout in (('probe', json.dumps(probe)),
                                         ('timeline', json.dumps(timeline)), ('decode', ''))]
        with patch.object(video, '_binary', return_value=sys.executable), \
             patch.object(video, '_run', side_effect=records), \
             patch.object(video, '_mp4_movie_tick', return_value=Fraction(1, 1000)):
            return video.verify_export(self.artifact, request)

    def test_rounded_lengths_verify_and_keep_the_recorded_tolerance(self):
        for fps, count, length in (('24', 5, '0.208008'), ('30', 5, '0.166016'),
                                   ('120', 5, '0.041016'), ('120', 1, '0.009000'),
                                   ('24', 1, '0.041016'), ('24', 1, '0.042000')):
            with self.subTest(fps=fps, frames=count, length=length):
                receipt = self.verify(fps, count, length)
                self.assertIs(receipt['verified'], True)
                self.assertEqual(Fraction(*receipt['duration'].values()), Fraction(length))
                # Receipts written before this rule compare this field exactly.
                self.assertEqual(Fraction(*receipt['timebase_tolerance'].values()),
                                 2*mp4_tick(Fraction(fps)))

    def test_exact_millisecond_cut_is_refused(self):
        self.assertTrue(self.verify('25', 5, '0.200000')['verified'])
        with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
            self.verify('25', 5, '0.198984')

    def test_one_frame_too_long_or_too_short_is_refused(self):
        for fps in ('24000/1001', '24', '30', '60', '120'):
            for count in (1, 2, 3, 5):
                for other in (count-1, count+1):
                    if other:
                        for length in whole_milliseconds(other/Fraction(fps)):
                            with self.subTest(fps=fps, frames=count, length_of=other), \
                                 self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
                                self.verify(fps, count, '%.6f' % length)

    def test_correct_length_does_not_excuse_wrong_frames(self):
        for fps in ('24', '120'):
            for count in (2, 3, 5):
                length = '%.6f' % (count/Fraction(fps))
                step = round(1/Fraction(fps)/mp4_tick(Fraction(fps)))
                for counted in (count-1, count+1):
                    with self.subTest(fps=fps, frames=count, counted=counted), \
                         self.assertRaisesRegex(ValueError, 'frame count mismatch'):
                        self.verify(fps, count, length, counted=counted)
                late = [index*step for index in range(count)]
                late[-1] += 2
                with self.subTest(fps=fps, frames=count, late=True), \
                     self.assertRaisesRegex(ValueError, 'presentation timestamp'):
                    self.verify(fps, count, length, stamps=late)

    def test_webm_gets_no_extra_millisecond(self):
        exact = Fraction(5, 24)
        self.assertIs(self.verify('24', 5, '%.6f' % exact, profile='vp9-webm')['verified'], True)
        for offset in (Fraction(25, 10000), -Fraction(25, 10000)):
            with self.subTest(offset=offset), \
                 self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
                self.verify('24', 5, '%.6f' % (exact+offset), profile='vp9-webm')


if __name__ == '__main__':
    unittest.main()
