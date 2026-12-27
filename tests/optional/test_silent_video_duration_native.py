"""Export movies of awkward lengths with the installed FFmpeg and ffprobe.

Versions of both tools round an MP4's length differently, so run this with an
old and a new FFmpeg to cover each kind. All frames are synthetic.
"""
from fractions import Fraction
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_silent_video_native as native

video = native.video


@unittest.skipUnless(native.MEDIA_AVAILABLE, 'FFmpeg/ffprobe integration tools unavailable')
class DurationNative(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='silent-duration-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.names = []
        # The movement makes libx264 use B-frames. Only then does the MP4 get
        # the edit list whose length newer FFmpeg versions round down.
        for index in range(9):
            frame = Image.linear_gradient('L').resize((96, 64)).convert('RGB')
            frame.paste((200, 120, 40), (index*4, 10, index*4+20, 40))
            self.names.append('%06d.png' % index)
            frame.save(self.root/self.names[-1])

    def request(self, count, fps, profile='h264-mp4'):
        fps = Fraction(fps)
        return video.make_request(video.build_source(self.root, self.names[:count],
            {'numerator': fps.numerator, 'denominator': fps.denominator}), profile)

    def no_edit_movie(self, count, fps, media_scale, movie_scale):
        muxer = subprocess.run(['ffmpeg', '-hide_banner', '-h', 'muxer=mp4'],
                               check=True, capture_output=True, timeout=30)
        if b'-movie_timescale' not in muxer.stdout:
            self.skipTest('FFmpeg MP4 muxer lacks movie_timescale')
        movie = self.root/'no-edit.mp4'
        subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-framerate', str(fps),
                        '-i', str(self.root/'%06d.png'), '-frames:v', str(count), '-vf', 'setsar=1',
                        '-c:v', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p', '-bf', '0',
                        '-use_editlist', '0', '-video_track_timescale', str(media_scale),
                        '-movie_timescale', str(movie_scale), str(movie)],
                       check=True, capture_output=True, timeout=30)
        self.assertNotIn(b'elst', movie.read_bytes())
        return movie

    def test_no_edit_list_cannot_hide_a_shortened_media_header(self):
        movie = self.no_edit_movie(8, 24, 12288, 1000)
        request = self.request(8, 24)
        self.assertTrue(video.verify_export(movie, request)['verified'])
        data = bytearray(movie.read_bytes())
        self.assertEqual(data.count(b'mdhd'), 1)
        start = data.index(b'mdhd')
        self.assertEqual(data[start+4], 0)
        self.assertEqual(int.from_bytes(data[start+16:start+20], 'big'), 12288)
        self.assertEqual(int.from_bytes(data[start+20:start+24], 'big'), 4096)
        data[start+20:start+24] = (4092).to_bytes(4, 'big')
        movie.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'presentation duration mismatch') as refused:
            video.verify_export(movie, request)
        stream = json.loads(refused.exception.evidence['probe']['stdout'])['streams'][0]
        self.assertEqual(int(stream['nb_read_frames']), 8)
        self.assertEqual(Fraction(stream['avg_frame_rate']), 24)

    def test_no_edit_list_coarse_movie_header_preserves_receipt(self):
        movie = self.no_edit_movie(3, 120, 120, 100)
        request = self.request(3, 120)
        data = movie.read_bytes()
        for kind, scale, duration in ((b'mdhd', 120, 3), (b'mvhd', 100, 3)):
            self.assertEqual(data.count(kind), 1)
            start = data.index(kind)
            self.assertEqual(data[start+4], 0)
            self.assertEqual(int.from_bytes(data[start+16:start+20], 'big'), scale)
            self.assertEqual(int.from_bytes(data[start+20:start+24], 'big'), duration)
        receipt = video.verify_export(movie, request)
        self.assertIn(Fraction(**receipt['duration']), (Fraction(25, 1000), Fraction(30, 1000)))
        self.assertEqual(Fraction(**receipt['timebase_tolerance']), Fraction(2, 120))
        self.assertTrue(video.validate_receipt(receipt, movie, request)['verified'])

    def test_fragmented_mp4_with_initial_samples_verifies_and_revalidates(self):
        movie = self.root/'fragmented-initial.mp4'
        request = self.request(6, 24)
        subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-framerate', '24',
                        '-i', str(self.root/'%06d.png'), '-frames:v', '6', '-vf', 'setsar=1',
                        '-c:v', 'libx264', '-crf', '18', '-threads', '1', '-pix_fmt', 'yuv420p',
                        '-bf', '0', '-g', '3', '-sc_threshold', '0',
                        '-movflags', '+frag_keyframe', str(movie)],
                       check=True, capture_output=True, timeout=30)
        data = movie.read_bytes()

        def boxes(start, end):
            offset = start
            found = []
            while offset < end:
                size = int.from_bytes(data[offset:offset+4], 'big')
                kind = data[offset+4:offset+8]
                header = 8
                if size == 1:
                    size = int.from_bytes(data[offset+8:offset+16], 'big')
                    header = 16
                elif size == 0:
                    size = end - offset
                found.append((kind, offset + header, offset + size))
                offset += size
            return found

        top = boxes(0, len(data))
        kinds = [kind for kind, _, _ in top]
        self.assertIn(b'moov', kinds)
        self.assertIn(b'moof', kinds)
        self.assertLess(kinds.index(b'mdat'), kinds.index(b'moof'))
        moov = next((s, e) for k, s, e in top if k == b'moov')
        trak = next((s, e) for k, s, e in boxes(*moov) if k == b'trak')
        mdia = next((s, e) for k, s, e in boxes(*trak) if k == b'mdia')
        mdhd_start, _ = next((s, e) for k, s, e in boxes(*mdia) if k == b'mdhd')
        version = data[mdhd_start]
        self.assertIn(version, (0, 1))
        width = (4, 8)[version]
        scale_start = mdhd_start + (12, 20)[version]
        scale = int.from_bytes(data[scale_start:scale_start+4], 'big')
        units = int.from_bytes(data[scale_start+4:scale_start+4+width], 'big')
        self.assertEqual(Fraction(units, scale), Fraction(3, 24))
        self.assertEqual(video._inspect_mp4(movie), (True, None))

        receipt = video.verify_export(movie, request, root=self.root)
        self.assertIs(receipt['verified'], True)
        self.assertEqual(receipt['frame_count'], 6)
        self.assertEqual(Fraction(**receipt['duration']), Fraction(6, 24))
        revalidated = video.validate_receipt(receipt, movie, request, root=self.root)
        self.assertIs(revalidated['verified'], True)
        self.assertEqual(revalidated['duration'], receipt['duration'])

    def test_every_length_exports_and_neighbouring_lengths_are_refused(self):
        for fps, counts in (('24', (5, 7, 8)), ('30', (4, 5)), ('90', (7, 8)),
                            ('120', (1, 2, 3, 5)), ('24000/1001', (1, 5)), ('30000/1001', (6,))):
            for count in counts:
                with self.subTest(fps=fps, frames=count):
                    movie = self.root/('%s-%d.mp4' % (fps.replace('/', '-'), count))
                    request = self.request(count, fps)
                    receipt = video.encode(request, self.root, movie)
                    self.assertEqual(receipt['frame_count'], count)
                    self.assertIs(video.verify_export(movie, request, root=self.root)['verified'], True)
                    for other in (count-1, count+1):
                        if other:
                            with self.assertRaisesRegex(ValueError, 'frame count mismatch'):
                                video.verify_export(movie, self.request(other, fps))

    def test_fine_movie_clock_cut_is_refused(self):
        muxer = subprocess.run(['ffmpeg', '-hide_banner', '-h', 'muxer=mp4'],
                               check=True, capture_output=True, timeout=30)
        if b'-movie_timescale' not in muxer.stdout:
            self.skipTest('FFmpeg MP4 muxer lacks movie_timescale')
        request = self.request(5, '120')
        original = self.root/'original.mp4'
        movie = self.root/'fine-clock.mp4'
        video.encode(request, self.root, original)
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(original),
                        '-c', 'copy', '-movie_timescale', '24000',
                        '-video_track_timescale', '24000', str(movie)],
                       check=True, capture_output=True, timeout=30)
        self.assertEqual(video._inspect_mp4(movie)[1].movie_tick, Fraction(1, 24000))
        self.assertTrue(video.verify_export(movie, request)['verified'])
        data = bytearray(movie.read_bytes())
        for box, length in ((b'mvhd', 20), (b'tkhd', 24), (b'elst', 12)):
            self.assertEqual(data.count(box), 1)
            start = data.index(box)
            self.assertEqual(data[start+4], 0)
            old = int.from_bytes(data[start+length:start+length+4], 'big')
            self.assertEqual(old, 1000)
            data[start+length:start+length+4] = (old-16).to_bytes(4, 'big')
        movie.write_bytes(data)
        with self.assertRaisesRegex(ValueError, 'presentation duration mismatch') as refused:
            video.verify_export(movie, request)
        stream = json.loads(refused.exception.evidence['probe']['stdout'])['streams'][0]
        self.assertEqual(int(stream['nb_read_frames']), 5)
        self.assertEqual(Fraction(stream['avg_frame_rate']), 120)

    def test_webm_lengths_export(self):
        for fps, count in (('24', 1), ('24', 5), ('30', 8), ('120', 3)):
            with self.subTest(fps=fps, frames=count):
                movie = self.root/('%s-%d.webm' % (fps, count))
                self.assertIs(video.encode(self.request(count, fps, 'vp9-webm'),
                                           self.root, movie)['verified'], True)

    def test_all_frames_but_a_length_cut_inside_the_last_one_is_refused(self):
        for fps, count, cut in (('24', 8, 20), ('30', 5, 16), ('24', 8, 2), ('25', 5, 1)):
            with self.subTest(fps=fps, frames=count, cut_milliseconds=cut):
                movie = self.root/('whole-%s-%d.mp4' % (fps, cut))
                request = self.request(count, fps)
                video.encode(request, self.root, movie)
                data = bytearray(movie.read_bytes())
                # Offsets from the box type, all version 0 with a 1000 Hz clock.
                for box, clock, length in ((b'mvhd', 16, 20), (b'tkhd', None, 24), (b'elst', None, 12)):
                    self.assertEqual(data.count(box), 1)
                    start = data.index(box)
                    self.assertEqual(data[start+4], 0)
                    if clock is not None:
                        self.assertEqual(int.from_bytes(data[start+clock:start+clock+4], 'big'), 1000)
                    old = int.from_bytes(data[start+length:start+length+4], 'big')
                    self.assertAlmostEqual(old, 1000*count/int(fps), delta=1)
                    data[start+length:start+length+4] = (old-cut).to_bytes(4, 'big')
                shortened = self.root/('cut-%s-%d.mp4' % (fps, cut))
                shortened.write_bytes(data)
                with self.assertRaisesRegex(ValueError, 'presentation duration mismatch') as refused:
                    video.verify_export(shortened, request, root=self.root)
                stream = json.loads(refused.exception.evidence['probe']['stdout'])['streams'][0]
                self.assertEqual(int(stream['nb_read_frames']), count)


if __name__ == '__main__':
    unittest.main()
