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


def timing_boxes(media_scale, media_units, movie_scale, movie_units, *, edit_units=None,
                 version=0, extended=False, major_brand=b'isom', fragmented=False,
                 padding=b'', brands=b'mp41', tables=b'', prefix=b'', edit_count=1,
                 edit_entries=None, composition_offset=None):
    def box(kind, body):
        size = len(body) + (16 if extended else 8)
        return ((b'\0\0\0\1' + kind + size.to_bytes(8, 'big')) if extended
                else size.to_bytes(4, 'big') + kind) + body

    width = (4, 8)[version]
    flags = bytes([version, 0, 0, 0])
    dates = flags + bytes(2*width)
    mvhd = box(b'mvhd', dates + movie_scale.to_bytes(4, 'big') + movie_units.to_bytes(width, 'big'))
    tkhd = box(b'tkhd', dates + bytes(8) + movie_units.to_bytes(width, 'big'))
    mdhd = box(b'mdhd', dates + media_scale.to_bytes(4, 'big') + media_units.to_bytes(width, 'big'))
    edits = b''
    if edit_entries is None and edit_units is not None:
        edit_entries = [(0, 0, 1)]*(edit_count-1) + [(edit_units, 0, 1)]
    if edit_entries is not None:
        entries = b''.join(duration.to_bytes(width, 'big') + start.to_bytes(width, 'big', signed=True)
                           + (rate << 16).to_bytes(4, 'big', signed=True)
                           for duration, start, rate in edit_entries)
        edits = box(b'edts', box(b'elst', flags + len(edit_entries).to_bytes(4, 'big') + entries))
    if composition_offset is not None:
        ctts = box(b'ctts', flags + (1).to_bytes(4, 'big') + (1).to_bytes(4, 'big')
                   + composition_offset.to_bytes(4, 'big', signed=bool(version)))
        tables += box(b'minf', box(b'stbl', ctts))
    ftyp = box(b'ftyp', major_brand + bytes(4) + brands)
    tail = box(b'mdat', b'\0') + box(b'moof', b'') + box(b'mdat', b'\0') if fragmented else b''
    track = box(b'trak', tkhd + edits + box(b'mdia', mdhd + tables))
    return ftyp + prefix + box(b'moov', padding + mvhd + track) + tail


class DurationArithmetic(unittest.TestCase):
    def mp4_matches(self, length, count, fps, tick, media_length, movie_tick, movie_length, edit_length):
        intervals = () if edit_length is None else ((Fraction(0), edit_length),)
        timing = video._MP4Timing(movie_tick, movie_length, movie_length, tick, media_length, edit_length, intervals)
        return video._mp4_duration_matches(timing, length, count/fps, tick, 1/(2*fps))

    def test_lengths_printed_by_real_ffmpeg_versions(self):
        for written, read, rate, count, tick, length in RECORDED:
            fps, tick, length = Fraction(rate), Fraction(tick), Fraction(length)
            exact = count/fps
            movie = Fraction(round(length*1000), 1000)
            edit = None if length == movie or abs(length-exact) <= 2*tick else movie

            def matches(frames):
                return self.mp4_matches(length, frames, fps, tick, exact, Fraction(1, 1000), movie, edit)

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
                    for stored in whole_milliseconds(exact):
                        # ffprobe also rounds the stored length to a stream tick.
                        for shown in (exact, stored, round(stored/tick)*tick):
                            accepted = self.mp4_matches(printed(shown), count, fps, tick, exact,
                                                        Fraction(1, 1000), stored, stored)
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
                            self.assertIs(video._track_duration_matches(
                                exact + sign*offset*tick, exact, tick, 1/(2*fps)), expected)

    def test_mp4_rescales_only_the_declared_edit_duration(self):
        fps, tick = Fraction(24), Fraction(1, 12288)
        exact = Fraction(1, 3)
        for boundary, rounding in ((Fraction(333, 1000), math.floor), (Fraction(334, 1000), math.ceil)):
            shown = printed(rounding(boundary/tick)*tick)
            with self.subTest(boundary=boundary):
                self.assertTrue(self.mp4_matches(shown, 8, fps, tick, exact,
                                                 Fraction(1, 1000), boundary, boundary))
                self.assertFalse(self.mp4_matches(shown, 8, fps, tick, exact,
                                                  Fraction(1, 1000), boundary, None))

    def test_exact_millisecond_has_no_extra_rounding_allowance(self):
        fps, tick = Fraction(25), Fraction(1, 12800)
        exact = Fraction(1, 5)
        for sign in (-1, 1):
            for offset, expected in ((2*tick, True), (2*tick + Fraction(1, 10**6), False),
                                     (Fraction(1, 1000), False)):
                with self.subTest(sign=sign, offset=offset):
                    self.assertIs(self.mp4_matches(exact + sign*offset, 5, fps, tick, exact,
                                                   Fraction(1, 1000), exact, exact), expected)

    def test_fine_movie_clock_refuses_a_millisecond_cut(self):
        fps, tick = Fraction(120), Fraction(1, 24000)
        exact = Fraction(5, 120)
        for scale in (1000, 24000, 48000):
            with self.subTest(scale=scale):
                movie = Fraction(round(exact*scale), scale)
                self.assertTrue(self.mp4_matches(exact, 5, fps, tick, exact, Fraction(1, scale), movie, movie))
                cut = Fraction(41, 1000)
                self.assertEqual(self.mp4_matches(cut, 5, fps, tick, exact, Fraction(1, scale), cut, cut),
                                 scale == 1000)

    def test_fine_movie_clock_preserves_track_tolerance(self):
        fps, tick = Fraction(120), Fraction(1, 24000)
        exact = 5/fps
        for offset, accepted in ((tick, True), (2*tick, True), (3*tick, False)):
            shown = exact - offset
            with self.subTest(offset=offset):
                self.assertIs(self.mp4_matches(shown, 5, fps, tick, exact, tick/2, shown, shown), accepted)

    def test_mp4_timing_box_versions_and_invalid_boxes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'movie.mp4'
            for version in (0, 1):
                data = timing_boxes(12288, 4096, 1000, 333, edit_units=333,
                                    version=version, extended=bool(version))
                path.write_bytes(data)
                self.assertEqual(video._inspect_mp4(path), (True, video._MP4Timing(
                    Fraction(1, 1000), Fraction(333, 1000), Fraction(333, 1000),
                    Fraction(1, 12288), Fraction(1, 3), Fraction(333, 1000), ((0, Fraction(333, 1000)),))))
                path.write_bytes(data + data)
                self.assertEqual(video._inspect_mp4(path), (False, None))
            for data in (b'', b'\x00\x00\x00\x20moov'):
                path.write_bytes(data)
                self.assertEqual(video._inspect_mp4(path), (False, None))
            for data in (timing_boxes(0, 4096, 1000, 333), timing_boxes(1, 1, 1, 1)[:20] + b'\x00\x00\x00\x0bmoovbad'):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    video._inspect_mp4(path)

    def test_coarse_stream_clock_does_not_hide_a_whole_frame(self):
        # Another writer may count one tick per frame. Two ticks are then two frames.
        for fps in RATES:
            for count in (1, 2, 3, 24):
                for actual in (count-1, count, count+1, count+2):
                    with self.subTest(fps=fps, frames=count, shown=actual):
                        self.assertIs(video._track_duration_matches(
                            actual/fps, count/fps, 1/fps, 1/(2*fps)), actual == count)

    def test_coarse_movie_clock_does_not_excuse_a_cut_edit(self):
        fps, tick, movie_tick = Fraction(120), Fraction(1, 120), Fraction(1, 100)
        exact, summary = Fraction(25, 1000), Fraction(20, 1000)
        self.assertTrue(self.mp4_matches(summary, 3, fps, tick, exact, movie_tick, summary, None))
        self.assertFalse(self.mp4_matches(summary, 3, fps, tick, exact, movie_tick, summary, summary))

    def test_fragmented_mp4_with_initial_samples_uses_strict_probe_check(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'fragmented.mp4'
            fps, tick, exact, half = Fraction(24), Fraction(1, 12288), Fraction(6, 24), Fraction(1, 48)
            for version in (0, 1):
                for edit_units in (None, 125):
                    data = timing_boxes(12288, 1536, 1000, 125, edit_units=edit_units,
                                        version=version, extended=bool(version), fragmented=True)
                    path.write_bytes(data)
                    with self.subTest(version=version, edit_units=edit_units):
                        matches, timing = video._inspect_mp4(path)
                        self.assertTrue(matches)
                        self.assertIsNone(timing)
                        self.assertTrue(video._mp4_duration_matches(timing, exact, exact, tick, half))
                        self.assertTrue(video._mp4_duration_matches(timing, exact + 2*tick, exact, tick, half))
                        self.assertFalse(video._mp4_duration_matches(timing, exact - 3*tick, exact, tick, half))
                        self.assertFalse(video._mp4_duration_matches(timing, Fraction(249, 1000), exact, tick, half))
                        self.assertFalse(video._mp4_duration_matches(timing, Fraction(125, 1000), exact, tick, half))
            # Duplicate moov or truncated trailing box still fails on fragmented files.
            base = timing_boxes(12288, 1536, 1000, 125, fragmented=True)
            path.write_bytes(base + base[20:])  # Omit the second ftyp.
            with self.assertRaises(ValueError):
                video._inspect_mp4(path)
            path.write_bytes(base + b'\x00\x00\x00\x20free')
            self.assertEqual(video._inspect_mp4(path), (False, None))


class DurationInVerifier(unittest.TestCase):
    """The same rule through verify_export, with synthetic probe transcripts."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='silent-duration-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.names = []
        for index in range(6):
            self.names.append('%d.png' % index)
            Image.new('RGB', (64, 48), (index*40, 60, 90)).save(self.root/self.names[-1])
        self.artifact = self.root/'synthetic.bin'

    def verify(self, fps, count, length, *, profile='h264-mp4', counted=None, stamps=None,
               media_scale=None, media_units=None, movie_scale=1000, movie_units=None, edit=True,
               previous_receipt=None, major_brand=b'isom', fragmented=False, **boxes):
        fps = Fraction(fps)
        source = video.build_source(self.root, self.names[:count],
                                    {'numerator': fps.numerator, 'denominator': fps.denominator})
        request = video.make_request(source, profile)
        settings = video.PROFILES[profile]
        if settings['container'] == 'mp4':
            tick = Fraction(1, media_scale) if media_scale else mp4_tick(fps)
            if movie_units is None:
                movie_units = round(Fraction(length)*movie_scale)
            if media_units is None:
                media_units = round(count/fps/tick)
            self.artifact.write_bytes(timing_boxes(tick.denominator, media_units,
                                                   movie_scale, movie_units,
                                                   edit_units=movie_units if edit else None,
                                                   major_brand=major_brand,
                                                   fragmented=fragmented, **boxes))
        else:
            tick = Fraction(1, 1000)
            # EBML header with a single DocType element.
            self.artifact.write_bytes(b'\x1a\x45\xdf\xa3\x87\x42\x82\x84webm')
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
             patch.object(video, '_run', side_effect=records):
            if previous_receipt is not None:
                return video.validate_receipt(previous_receipt, self.artifact, request)
            return video.verify_export(self.artifact, request)

    def test_verifier_shares_mp4_metadata_budget(self):
        def box(kind, body=b''):
            return (8 + len(body)).to_bytes(4, 'big') + kind + body

        original = Path.open

        def observe(path, mode='r', *args, **kwargs):
            stream = original(path, mode, *args, **kwargs)
            if mode == 'rb' and path.name == 'artifact.mp4':
                read = stream.read

                def measure(length=-1):
                    data = read(length)
                    # Exclude the two whole-file digest passes.
                    if length != 1024*1024:
                        reads.append(len(data))
                    return data

                stream.read = measure
            return stream

        # Include finalized ISO movies whose identity and timing walks both
        # need the moov, trak and mdia children.
        counts = b''.join(box(kind, bytes(8 if kind == b'stsz' else 4) + b'\0\0\0\1')
                          for kind in (b'stsd', b'stts', b'stsc', b'stsz', b'stco'))
        extended = b'\0\0\0\1free' + (16).to_bytes(8, 'big')
        for finalized in (False, True):
            tables = box(b'minf', box(b'stbl', counts)) if finalized else b''
            brand = b'iso5' if finalized else b'mp41'
            # Ten headers, 12 ftyp bytes, 23 header timing bytes and 17
            # edit bytes. A finalized table adds seven headers and five counts.
            headers = 10 + 7*finalized
            fixed = headers*8 + 12 + 23 + 17 + 20*finalized
            remaining = video.MAX_CONTAINER_HEADER_BYTES - fixed
            for limit in ('boxes', 'bytes', 'edits'):
                for over in (False, True):
                    brands, padding, edits = brand, b'', 1
                    if limit == 'boxes':
                        padding = box(b'free')*(video.MAX_CONTAINER_BOXES - headers + over)
                    elif limit == 'bytes':
                        padding = extended*(remaining//16 - 16 + over)
                        brands += bytes(256 + remaining%16)
                    else:
                        brands += bytes(remaining%12)
                        edits += remaining//12 + over
                    reads = []
                    with self.subTest(finalized=finalized, limit=limit, over=over), patch.object(Path, 'open', observe):
                        options = dict(major_brand=brand, brands=brands, padding=padding,
                                       tables=tables, prefix=box(b'mdat', b'x'), edit_count=edits)
                        if over:
                            with self.assertRaises(ValueError):
                                self.verify('24', 6, '0.250000', **options)
                        else:
                            self.assertTrue(self.verify('24', 6, '0.250000', **options)['verified'])
                        expected = fixed + len(padding) if limit == 'boxes' else video.MAX_CONTAINER_HEADER_BYTES
                        self.assertLessEqual(sum(reads), expected)
                        if not over:
                            self.assertEqual(sum(reads), expected)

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

    def test_rounded_duration_still_requires_mp4_identity(self):
        self.assertTrue(self.verify('24', 5, '0.208008')['verified'])
        with self.assertRaisesRegex(ValueError, 'encoded container mismatch'):
            self.verify('24', 5, '0.208008', major_brand=b'qt  ')

    def test_legacy_coarse_movie_summary_and_receipt_are_accepted(self):
        # ffprobe 5.1 reports 30 ms from mvhd for three exact 120 fps samples.
        timing = dict(media_scale=120, movie_scale=100, edit=False)
        legacy = self.verify('120', 3, '0.030000', **timing)
        self.assertEqual(Fraction(**legacy['duration']), Fraction(30, 1000))
        self.assertEqual(Fraction(**legacy['timebase_tolerance']), Fraction(2, 120))
        rechecked = self.verify('120', 3, '0.030000', **timing, previous_receipt=legacy)
        self.assertEqual(rechecked, legacy)

    def test_trimmed_presentation_verifies_and_revalidates(self):
        # At 25 fps each stored frame spans 512 media ticks. Present five of six.
        for version in (0, 1):
            for start in (512, 0):
                with self.subTest(version=version, start=start):
                    options = dict(media_scale=12800, media_units=3072, version=version,
                                   edit_entries=[(200, start, 1)])
                    receipt = self.verify('25', 5, '0.200000', **options)
                    self.assertTrue(receipt['verified'])
                    self.assertEqual(receipt['frame_count'], 5)
                    self.assertEqual(Fraction(**receipt['duration']), Fraction(1, 5))
                    self.assertEqual(self.verify('25', 5, '0.200000', **options,
                                                 previous_receipt=receipt), receipt)

    def test_replayed_media_verifies_and_revalidates(self):
        # Two 80 ms edits present four frames using only two or three stored
        # frames. In the overlapping case the first edit reaches furthest.
        for version in (0, 1):
            for start in (0, 512):
                with self.subTest(version=version, start=start):
                    end = start + 1024
                    options = dict(media_scale=12800, version=version,
                                   edit_entries=[(80, start, 1), (80, 0, 1)])
                    receipt = self.verify('25', 4, '0.160000', media_units=end, **options)
                    self.assertEqual(receipt['frame_count'], 4)
                    self.assertEqual(Fraction(**receipt['duration']), Fraction(4, 25))
                    self.assertEqual(self.verify('25', 4, '0.160000', media_units=end,
                                                 previous_receipt=receipt, **options), receipt)
                    with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
                        self.verify('25', 4, '0.160000', media_units=end-3, **options)

    def test_replay_still_requires_the_full_presentation(self):
        options = dict(media_scale=12800, media_units=1024, edit_entries=[(80, 0, 1), (80, 0, 1)])
        with self.assertRaisesRegex(ValueError, 'frame count mismatch'):
            self.verify('25', 4, '0.160000', counted=2, **options)
        with self.assertRaisesRegex(ValueError, 'presentation timestamp'):
            self.verify('25', 4, '0.160000', stamps=[0, 512, 0, 512], **options)
        with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
            self.verify('25', 4, '0.160000', media_units=1024, edit_entries=[(80, 0, 1), (40, 0, 1)])

    def test_trim_requires_media_for_the_selected_interval(self):
        for version in (0, 1):
            for units in (2556, 2560, 3069):
                with self.subTest(version=version, units=units), \
                     self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
                    self.verify('25', 5, '0.200000', media_units=units, version=version,
                                edit_entries=[(200, 512, 1)])
        # Surplus media requires an edit that actually selects the presentation.
        for entries in ([], [(200, -1, 1)], [(200, 512, 0)], [(200, 512, 2)]):
            with self.subTest(entries=entries), \
                 self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
                self.verify('25', 5, '0.200000', media_units=3072, edit_entries=entries)
        with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
            self.verify('25', 5, '0.200000', media_units=3072, edit=False)

    def test_trim_checks_each_media_interval(self):
        # Show the last two frames, then the first three.
        entries = [(80, 2048, 1), (120, 0, 1)]
        self.assertTrue(self.verify('25', 5, '0.200000', media_units=3072, edit_entries=entries)['verified'])
        with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
            self.verify('25', 5, '0.200000', media_units=2560, edit_entries=entries)

        # Only the second segment is rounded. Its rounding must not shift
        # the end of the first segment away from the end of the media.
        for ms in (83, 84):
            entries = [(125, 1536, 1), (ms, 0, 1)]
            options = dict(edit_entries=entries, movie_units=125+ms)
            with self.subTest(ms=ms):
                self.assertTrue(self.verify('24', 5, '0.208333', media_units=3072, **options)['verified'])
                with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
                    self.verify('24', 5, '0.208333', media_units=3068, **options)

    def test_trim_accounts_for_composition_delay_and_movie_rounding(self):
        # FFmpeg offsets the first presentation time when encoding B-frames.
        # Only the extra 512 ticks skip a frame. The edit can round either way.
        for length, units in (('0.208008', 208), ('0.209000', 209)):
            for skip in (0, 512):
                options = dict(composition_offset=1024, edit_entries=[(units, 1024+skip, 1)])
                with self.subTest(length=length, skip=skip):
                    self.assertTrue(self.verify('24', 5, length, media_units=2560+skip, **options)['verified'])
                    with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
                        self.verify('24', 5, length, media_units=2556+skip, **options)

    def test_correct_movie_header_cannot_hide_a_shortened_media_header(self):
        self.assertTrue(self.verify('24', 5, '0.209000', edit=False)['verified'])
        with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
            self.verify('24', 5, '0.209000', media_units=2556, edit=False)

    def test_fragmented_mp4_with_initial_samples_verifies_and_revalidates(self):
        # Six 24 fps frames split across three initial moov samples (1536 ticks,
        # 125 ms) and a later moof fragment, with exact full probe duration.
        for edit in (False, True):
            partial = dict(media_units=1536, movie_units=125, edit=edit, fragmented=True)
            with self.subTest(edit=edit):
                receipt = self.verify('24', 6, '0.250000', **partial)
                self.assertIs(receipt['verified'], True)
                self.assertEqual(Fraction(**receipt['duration']), Fraction(6, 24))
                self.assertEqual(Fraction(**receipt['timebase_tolerance']), Fraction(2, 12288))
                rechecked = self.verify('24', 6, '0.250000', **partial, previous_receipt=receipt)
                self.assertEqual(rechecked, receipt)
                for bad_length in ('0.249000', '0.125000'):
                    with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
                        self.verify('24', 6, bad_length, **partial)
        # Without fragments, the same partial moov headers are still refused.
        with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
            self.verify('24', 6, '0.250000', media_units=1536, movie_units=125, edit=False,
                        fragmented=False)
        # Fragmented movies without full container timing get no extra millisecond.
        partial_five = dict(media_units=1536, movie_units=125, edit=True, fragmented=True)
        self.assertTrue(self.verify('24', 5, '0.208333', **partial_five)['verified'])
        with self.assertRaisesRegex(ValueError, 'presentation duration mismatch'):
            self.verify('24', 5, '0.208008', **partial_five)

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
