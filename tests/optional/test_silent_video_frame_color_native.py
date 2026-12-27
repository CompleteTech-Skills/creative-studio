"""Actual movies from frames that carry color chunks, compared with untagged copies."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import silent_video as video
from production_render import render_scene
from test_production_render import fixture_project
from test_silent_video_frame_color import (GAMMA, PRIMARIES, SRGB, SRGB_COLORANTS, SRGB_CURVE, TURNED, FPS, icc_profile,
                                           iccp, plain, tagged)

MEDIA_AVAILABLE = bool(shutil.which('ffmpeg') and shutil.which('ffprobe') and video.secure_publication_supported())
if os.environ.get('HATCH_SILENT_MEDIA_TEST') == '1' and not MEDIA_AVAILABLE:
    raise RuntimeError('HATCH_SILENT_MEDIA_TEST requires real FFmpeg and ffprobe')


@unittest.skipUnless(MEDIA_AVAILABLE, 'FFmpeg/ffprobe integration tools unavailable')
class FrameColorMedia(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='silent-color-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_tool(self, name, *arguments):
        result = subprocess.run([shutil.which(name), '-v', 'error', *map(str, arguments)],
                                capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors='replace'))
        return result.stdout

    def movie(self, source, root, profile):
        """Return the decoded picture and everything ffprobe says about color."""
        output = self.root / ('film-%d%s' % (len(list(self.root.glob('film-*'))), video.PROFILES[profile]['extension']))
        receipt = video.encode(video.make_request(source, profile), root, output)
        self.assertTrue(receipt['verified'])
        report = json.loads(self.run_tool('ffprobe', '-show_streams', '-show_frames', '-of', 'json', output))
        stream = report['streams'][0]
        color = {key: stream.get(key, 'unknown') for key in ('color_space', 'color_transfer', 'color_primaries')}
        side = {item['side_data_type'].lower() for holder in (stream, *report['frames'])
                for item in holder.get('side_data_list', ())}
        self.assertEqual(set(color.values()), {'unknown'})
        self.assertFalse([name for name in side if 'icc' in name or 'mastering' in name or 'light' in name])
        return self.run_tool('ffmpeg', '-i', output, '-f', 'rawvideo', '-')

    def test_opaque_production_scene_exports_like_its_untagged_copy(self):
        bundle = fixture_project(self.root / 'project')
        bundle['project']['render']['background'] = '#203040ff'
        render = self.root / 'render'
        manifest = render_scene(bundle, 'scene-one', render)
        copies = self.root / 'copies'
        copies.mkdir()
        names = []
        for frame in manifest['frames']:
            names.append(Path(frame['path']).name)
            with Image.open(render / frame['path']) as image:
                self.assertIn('srgb', image.info)
                (copies / names[-1]).write_bytes(plain(Image.frombytes(image.mode, image.size, image.tobytes())))
        for profile in ('h264-mp4', 'vp9-webm'):
            with self.subTest(profile=profile):
                exported = self.movie(video.source_from_production(render), render, profile)
                untagged = self.movie(video.build_source(copies, names, manifest['fps']), copies, profile)
                self.assertEqual(exported, untagged)

    def test_every_accepted_color_chunk_gives_the_untagged_movie(self):
        # FFmpeg 9 obeys the EXIF turn. The check of the finished movie doesn't.
        frames = [plain(Image.linear_gradient('L').resize((64, 48)).rotate(90 * index).convert('RGB'))
                  for index in range(3)]
        decoded = {}
        for label, chunks in {'untagged': (), 'numbers': (GAMMA, PRIMARIES), 'cICP': ((b'cICP', bytes((1, 13, 0, 1))),),
                              'ICC': (iccp(icc_profile(*SRGB_COLORANTS, SRGB_CURVE)),), 'EXIF': (SRGB, TURNED)}.items():
            root = self.root / label
            root.mkdir()
            names = ['%d.png' % index for index in range(len(frames))]
            for name, data in zip(names, frames):
                (root / name).write_bytes(tagged(data, *chunks))
            with self.subTest(color=label):
                decoded[label] = self.movie(video.build_source(root, names, FPS), root, 'h264-mp4')
                self.assertEqual(decoded[label], decoded['untagged'])

    def test_a_finished_movie_with_srgb_tags_is_still_refused(self):
        frames = [plain(Image.new('RGB', (64, 48), (index * 40, 90, 200))) for index in range(3)]
        for index, data in enumerate(frames):
            (self.root / ('%06d.png' % index)).write_bytes(data)
        request = video.make_request(video.build_source(self.root, ['%06d.png' % i for i in range(3)], FPS))
        good = self.root / 'good.mp4'
        video.encode(request, self.root, good)
        # Tag the finished stream, because FFmpeg 9 ignores tags asked of the encoder.
        for tag in ('colour_primaries=1', 'transfer_characteristics=13', 'matrix_coefficients=1'):
            output = self.root / (tag + '.mp4')
            self.run_tool('ffmpeg', '-i', good, '-c', 'copy', '-bsf:v', 'h264_metadata=' + tag, output)
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, 'unexpected color properties'):
                video.verify_export(output, request, root=self.root)


if __name__ == '__main__':
    unittest.main()
