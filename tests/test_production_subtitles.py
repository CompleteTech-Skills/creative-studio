"""Caption timing, text escaping and publication on synthetic 2D projects."""
import contextlib
import copy
from fractions import Fraction
import html
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import production_subtitles as subtitles
from production_contracts import load_project
from production_fixture import build_fixture_project, refresh_project_hashes
from production_render import audio_fixture, file_hash, render_scene
from rig_errors import RigError

FPS = {'numerator': 12, 'denominator': 1}
STAMP = r'(\d{2}):([0-5]\d):([0-5]\d)[,.](\d{3})'
TIMING = {'srt': re.compile(STAMP.replace('[,.]', ',') + ' --> ' + STAMP.replace('[,.]', ',')),
          'vtt': re.compile(STAMP.replace('[,.]', r'\.') + ' --> ' + STAMP.replace('[,.]', r'\.'))}


def parse(text, kind):
    """Minimal strict reader: [(start ms, end ms, [lines])]."""
    blocks = text.removesuffix('\n').split('\n\n')
    if kind == 'vtt':
        assert blocks.pop(0) == 'WEBVTT', text
    result = []
    for index, block in enumerate(blocks, 1):
        lines = block.split('\n')
        if kind == 'srt':
            assert lines.pop(0) == str(index), block
        match = TIMING[kind].fullmatch(lines.pop(0))
        assert match and lines and all(lines), block
        h, m, s, ms, h2, m2, s2, ms2 = map(int, match.groups())
        result.append((((h * 60 + m) * 60 + s) * 1000 + ms, ((h2 * 60 + m2) * 60 + s2) * 1000 + ms2, lines))
    return result


class SubtitleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-subtitles-')
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.root = self.home / 'project'
        build_fixture_project(self.root)
        # Two 12-frame shots, so the second starts at frame 12.
        scene = self.read('first-scene.json')
        second = copy.deepcopy(scene['shots'][0])
        second['id'] = 'answer'
        scene['shots'].append(second)
        self.write('first-scene.json', scene)

    def read(self, name):
        return json.loads((self.root / name).read_text(encoding='utf-8'))

    def write(self, name, value):
        # ASCII escapes allow a lone surrogate, as hostile input could.
        (self.root / name).write_text(json.dumps(value), encoding='utf-8')
        refresh_project_hashes(self.root)

    def say(self, shot, start, duration, speaker='a', text='Hello.', gain=1):
        scene = self.read('first-scene.json')
        record = scene['shots'][shot]
        identity = f'line-{shot}-{len(record["audio"])}'
        path = self.root / 'audio' / (identity + '.wav')
        audio = audio_fixture(path, duration_frames=duration, sample_rate=24000)
        record['audio'].append({'id': identity, 'speaker': speaker, 'text': text, 'gain': gain,
                                'file': {'path': 'audio/' + path.name, 'sha256': audio['sha256']},
                                'start_frame': start, 'duration_frames': duration,
                                'provenance': audio['provenance'], 'mouth_cues': []})
        self.write('first-scene.json', scene)

    def rename(self, identity, name):
        cast = self.read('cast.json')
        next(item for item in cast['characters'] if item['id'] == identity)['name'] = name
        self.write('cast.json', cast)

    def export(self, **options):
        options = options or {'scene_id': 'first-scene'}
        destination = Path(tempfile.mkdtemp(dir=self.home)) / 'captions'
        result = subtitles.export_subtitles(self.root, destination, **options)
        text = {kind: (destination / ('subtitles.' + kind)).read_bytes().decode('utf-8') for kind in ('srt', 'vtt')}
        cues = parse(text['srt'], 'srt')
        self.assertEqual([cue[:2] for cue in cues], [cue[:2] for cue in parse(text['vtt'], 'vtt')])
        self.assertEqual(result['cues'], len(cues))
        for first, second in zip(cues, cues[1:]):
            self.assertLessEqual(first[1], second[0])
        return result, text, cues

    def rejects(self, code, call, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], code)
        self.assertNotIn(str(self.home), json.dumps(caught.exception.report))
        return caught.exception.report

    def command(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = subtitles.main([str(item) for item in args])
        self.assertNotIn(str(self.home), out.getvalue() + err.getvalue())
        return code, json.loads(out.getvalue() or err.getvalue())

    def test_exact_files_follow_the_scene_cut(self):
        self.rename('a', 'Milo')
        self.rename('b', 'Luma')
        self.say(0, 6, 6, 'a', 'Ready?')  # Ends exactly on the cut.
        self.say(1, 0, 7, 'b', 'Ready.')
        result, text, _ = self.export()
        self.assertEqual(text['srt'], '1\n00:00:00,500 --> 00:00:01,000\nMilo: Ready?\n\n'
                                      '2\n00:00:01,000 --> 00:00:01,583\nLuma: Ready.\n')
        self.assertEqual(text['vtt'], 'WEBVTT\n\n00:00:00.500 --> 00:00:01.000\nMilo: Ready?\n\n'
                                      '00:00:01.000 --> 00:00:01.583\nLuma: Ready.\n')
        self.assertEqual((result['frame_count'], result['dialogue_lines'], result['fps']), (24, 2, FPS))
        self.assertEqual(self.export()[0]['files'], result['files'])

    def test_cues_match_the_rendered_dialogue_timeline(self):
        self.say(0, 2, 5, 'a')
        self.say(1, 3, 8, 'b')
        bundle = load_project(self.root)
        manifest = render_scene(bundle, 'first-scene', self.home / 'render', track_layers=False)
        cues = subtitles.dialogue_cues(bundle, scene_id='first-scene')
        self.assertEqual([(cue['start_frame'], cue['end_frame']) for cue in cues['cues']],
                         [(line['start_frame'], line['end_frame']) for line in manifest['dialogue']])
        self.assertEqual(cues['frame_count'], manifest['frame_count'])

    def test_a_single_shot_starts_at_zero(self):
        self.say(0, 0, 3)
        self.say(1, 6, 3, 'b')
        result, _, cues = self.export(shot_id='answer')
        self.assertEqual([cue[:2] for cue in cues], [(500, 750)])
        self.assertEqual((result['scene_id'], result['shot_id'], result['frame_count']), ('first-scene', 'answer', 12))

    def test_overlapping_lines_are_split_and_kept_for_their_whole_interval(self):
        self.rename('a', 'Milo')
        self.rename('b', 'Luma')
        self.say(0, 6, 6, 'b', 'Second.')
        self.say(0, 0, 9, 'a', 'First.')
        cues = self.export()[2]
        self.assertEqual(cues, [(0, 500, ['Milo: First.']), (500, 750, ['Milo: First.', 'Luma: Second.']),
                                (750, 1000, ['Luma: Second.'])])

    def test_rational_rate_has_no_drift(self):
        cues = [{'start_frame': frame, 'end_frame': frame + 1, 'lines': ['x']} for frame in range(0, 18000, 7)]
        fps = {'numerator': 30000, 'denominator': 1001}
        for kind, write in (('srt', subtitles.format_srt), ('vtt', subtitles.format_vtt)):
            for cue, (start, end, _) in zip(cues, parse(write(cues, fps), kind), strict=True):
                for frame, shown in ((cue['start_frame'], start), (cue['end_frame'], end)):
                    self.assertLessEqual(abs(Fraction(frame * 1001000, 30000) - shown), Fraction(1, 2))

    def test_long_scenes_show_hours(self):
        cue = {'start_frame': 3599, 'end_frame': 18000, 'lines': ['x']}
        text = subtitles.format_srt([cue], {'numerator': 1, 'denominator': 1})
        self.assertIn('00:59:59,000 --> 05:00:00,000', text)

    def test_text_cannot_add_cues_or_markup(self):
        self.rename('a', 'Mi\nlo <i>')
        hostile = 'One\r\n\r\n2\n00:00:00,000 --> 00:00:09,000\u2028<b>{\\an8}</b>\x00 &lt; end\u00a0!'
        self.say(0, 0, 6, 'a', hostile)
        _, text, cues = self.export()
        plain = 'Mi lo <i>: One 2 00:00:00,000 --> 00:00:09,000 <b>{\\an8}</b> &lt; end\u00a0!'
        self.assertEqual(len(cues), 1)
        payload = parse(text['vtt'], 'vtt')[0][2]
        self.assertEqual([html.unescape(line) for line in payload], [plain])
        self.assertNotRegex(payload[0], '[<>]|&(?!amp;|lt;|gt;)')
        self.assertEqual(cues[0][2], [plain.translate(str.maketrans('<>{}', '\u2039\u203a()'))])

    def test_text_that_cannot_be_shown_is_refused(self):
        for text, code in (('bad \ud800', 'SUBTITLES_TEXT'), (' \n\t\u200b', 'SUBTITLES_TEXT')):
            with self.subTest(text=ascii(text)):
                bundle = load_project(self.root)
                bundle['shots']['exchange']['audio'] = [{'id': 'line', 'speaker': 'a', 'text': text, 'gain': 1,
                                                         'start_frame': 0, 'duration_frames': 1}]
                self.rejects(code, subtitles.dialogue_cues, bundle, scene_id='first-scene')
        self.say(0, 0, 6, 'a', 'bad \ud800')
        self.rejects('SUBTITLES_TEXT', self.export)

    def test_sound_without_a_speaker_and_silent_lines(self):
        self.say(0, 0, 3, 'a', 'Hello.')
        self.say(0, 3, 3, None, 'Door closes')
        self.say(0, 6, 3, 'a', 'Muted.', gain=0)
        result, text, cues = self.export()
        self.assertEqual((len(cues), result['omitted_unattributed'], result['omitted_muted']), (1, 1, 1))
        result, text, cues = self.export(scene_id='first-scene', include_unattributed=True)
        self.assertEqual((len(cues), result['omitted_unattributed']), (2, 0))
        self.assertIn('\nDoor closes\n', text['vtt'])
        self.assertNotIn('Muted.', text['vtt'])

    def test_bad_intervals_are_refused(self):
        cue = {'start_frame': 4, 'end_frame': 8, 'lines': ['x']}
        for change in ({'end_frame': 4}, {'end_frame': 2}, {'start_frame': -1}, {'start_frame': 4.5}, {'end_frame': True}):
            for write in (subtitles.format_srt, subtitles.format_vtt):
                with self.subTest(change=change, write=write.__name__):
                    self.rejects('SUBTITLES_TIMING', write, [{**cue, **change}], FPS)
        self.rejects('SUBTITLES_TIMING', subtitles.format_srt, [cue, {**cue, 'start_frame': 7, 'end_frame': 9}], FPS)
        self.rejects('SUBTITLES_FPS', subtitles.format_srt, [cue], {'numerator': 0, 'denominator': 1})
        self.say(0, 2, 4)
        for change in ({'duration_frames': 0}, {'duration_frames': -2}, {'start_frame': -1}, {'duration_frames': 11}):
            with self.subTest(change=change):
                bundle = load_project(self.root)
                bundle['shots']['exchange']['audio'][0].update(change)
                self.rejects('SUBTITLES_TIMING', subtitles.dialogue_cues, bundle, scene_id='first-scene')

    def test_repeated_overlaps_cannot_multiply_the_output(self):
        bundle = load_project(self.root)
        bundle['shots']['exchange']['audio'] = [
            {'id': f'line-{index}', 'speaker': 'a', 'text': 'x' * 16384, 'gain': 1,
             'start_frame': index % 12, 'duration_frames': 12 - index % 12} for index in range(256)]
        self.rejects('SUBTITLES_LIMIT', subtitles.dialogue_cues, bundle, scene_id='first-scene')

    def test_command_reports_success_and_errors_without_paths(self):
        destination = self.home / 'new' / 'captions'
        base = ('--project', self.root, '--destination', destination)
        code, report = self.command(*base, '--scene', 'first-scene')
        self.assertEqual((code, report['error']['code']), (2, 'SUBTITLES_EMPTY'))
        self.assertFalse(destination.parent.exists())
        self.say(0, 0, 3)
        for target in (('--scene', 'private-name'), ('--shot', 'private-name')):
            code, report = self.command(*base, *target)
            self.assertEqual((code, report['error']['code']), (2, 'SUBTITLES_TARGET'))
            self.assertNotIn('private-name', json.dumps(report))
        code, report = self.command('--project', self.root / 'project.json', '--destination', destination,
                                    '--scene', 'first-scene')
        self.assertEqual((code, report['ok']), (0, True))
        self.assertEqual(sorted(path.name for path in destination.iterdir()), ['subtitles.srt', 'subtitles.vtt'])
        self.assertEqual(list(destination.parent.iterdir()), [destination])
        for item in report['files']:
            self.assertEqual(item['sha256'], file_hash(destination / item['path']))
        before = (destination / 'subtitles.srt').read_bytes()
        code, report = self.command(*base, '--scene', 'first-scene')
        self.assertEqual((code, report['error']['code']), (2, 'SUBTITLES_EXISTS'))
        self.assertEqual((destination / 'subtitles.srt').read_bytes(), before)

    def test_invalid_projects_and_folders(self):
        self.say(0, 0, 3)
        blocker = self.home / 'file'
        blocker.write_text('x', encoding='utf-8')
        self.rejects('SUBTITLES_OUTPUT', subtitles.export_subtitles, self.root, blocker / 'captions',
                     scene_id='first-scene')
        self.rejects('SUBTITLES_OUTPUT', subtitles.export_subtitles, self.root, self.home / 'bad\0name',
                     scene_id='first-scene')
        missing = self.home / 'missing'
        self.rejects('SUBTITLES_PROJECT', subtitles.export_subtitles, missing, self.home / 'out', scene_id='x')
        image = next((self.root / 'art').glob('*.png'))
        original = image.read_bytes()
        image.write_bytes(original[:40])
        refresh_project_hashes(self.root)
        self.rejects('SUBTITLES_PROJECT', subtitles.export_subtitles, self.root, self.home / 'out',
                     scene_id='first-scene')
        image.write_bytes(original)
        project = self.read('project.json')
        project['secret-field'] = 1
        (self.root / 'project.json').write_text(json.dumps(project), encoding='utf-8')
        report = self.rejects('SUBTITLES_PROJECT', subtitles.export_subtitles, self.root, self.home / 'out',
                              scene_id='first-scene')
        self.assertNotIn('secret-field', json.dumps(report))
        self.assertFalse((self.home / 'out').exists())

    def test_an_existing_folder_that_appears_late_is_kept(self):
        self.say(0, 0, 3)
        destination = self.home / 'captions'
        with mock.patch.object(subtitles.os.path, 'lexists', return_value=False):
            destination.mkdir()
            self.rejects('SUBTITLES_OUTPUT', subtitles.export_subtitles, self.root, destination,
                         scene_id='first-scene')
        self.assertEqual(list(destination.iterdir()), [])

    def test_missing_pillow_is_a_clear_error(self):
        blocked = {'PIL': None, 'production_contracts': None, 'production_render': None}
        with mock.patch.dict(sys.modules, blocked):
            code, report = self.command('--project', self.root, '--scene', 'x', '--destination', self.home / 'out')
        self.assertEqual((code, report['error']['code']), (2, 'SUBTITLES_DEPENDENCY'))

    if os.name == 'posix':  # Creating links needs a privilege on Windows.
        def test_a_folder_link_to_itself_is_refused(self):
            self.say(0, 0, 3)
            loop = self.home / 'loop'
            loop.symlink_to(loop)
            self.rejects('SUBTITLES_PROJECT', subtitles.export_subtitles, loop, self.home / 'out', scene_id='x')
            self.rejects('SUBTITLES_EXISTS', subtitles.export_subtitles, self.root, loop, scene_id='first-scene')
            self.rejects('SUBTITLES_OUTPUT', subtitles.export_subtitles, self.root, loop / 'captions',
                         scene_id='first-scene')


if __name__ == '__main__':
    unittest.main()
