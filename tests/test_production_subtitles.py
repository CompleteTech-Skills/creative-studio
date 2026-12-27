"""Caption timing, text escaping and publication on synthetic 2D projects."""
import contextlib
import copy
import errno
from fractions import Fraction
import html
import io
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zlib

from PIL import Image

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
        error = caught.exception
        self.assertEqual(error.report['code'], code)
        self.assertNotIn(json.dumps(str(self.home))[1:-1], json.dumps(error.report))
        pending = [error]
        seen = set()
        while pending:
            linked = pending.pop()
            if linked is None or linked in seen:
                continue
            seen.add(linked)
            self.assertNotIn(str(self.home), str(linked))
            self.assertNotIn('secret-field', str(linked))
            pending.extend((linked.__cause__, linked.__context__))
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)
        return error.report

    def command(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = subtitles.main([str(item) for item in args])
        self.assertNotIn(json.dumps(str(self.home))[1:-1], out.getvalue() + err.getvalue())
        return code, json.loads(out.getvalue() or err.getvalue())

    def test_exact_files_follow_the_scene_cut(self):
        self.rename('a', 'Milo')
        self.rename('b', 'Luma')
        scene = self.read('first-scene.json')
        scene['shots'][0]['duration_frames'] = 14
        self.write('first-scene.json', scene)
        self.say(0, 8, 6, 'a', 'Ready?')  # Ends on the cut at 1166 2/3 ms.
        self.say(1, 0, 7, 'b', 'Ready.')
        result, text, _ = self.export()
        self.assertEqual(text['srt'], '1\n00:00:00,666 --> 00:00:01,166\nMilo: Ready?\n\n'
                                      '2\n00:00:01,166 --> 00:00:01,750\nLuma: Ready.\n')
        self.assertEqual(text['vtt'], 'WEBVTT\n\n00:00:00.666 --> 00:00:01.166\nMilo: Ready?\n\n'
                                      '00:00:01.166 --> 00:00:01.750\nLuma: Ready.\n')
        self.assertEqual((result['frame_count'], result['dialogue_lines'], result['fps']), (26, 2, FPS))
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

    def test_export_requires_exactly_one_target(self):
        self.say(0, 0, 3)
        destination = self.home / 'out'
        for target in ({}, {'scene_id': 'first-scene', 'shot_id': 'exchange'}):
            with self.subTest(target=target):
                self.rejects('SUBTITLES_TARGET', subtitles.export_subtitles, self.root, destination, **target)
                self.assertFalse(destination.exists())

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
                    self.assertTrue(0 <= Fraction(frame * 1001000, 30000) - shown < 1)

    def test_boundaries_take_effect_on_the_authored_frame(self):
        cues = [{'start_frame': frame, 'end_frame': frame + 1, 'lines': ['x']} for frame in range(240)]
        for numerator, denominator in ((1, 1), (12, 1), (30000, 1001), (60, 1), (120, 1)):
            fps = {'numerator': numerator, 'denominator': denominator}
            frame_ms = Fraction(1000 * denominator, numerator)
            for kind, write in (('srt', subtitles.format_srt), ('vtt', subtitles.format_vtt)):
                with self.subTest(fps=fps, kind=kind):
                    for cue, (start, end, _) in zip(cues, parse(write(cues, fps), kind), strict=True):
                        frame = cue['start_frame']
                        self.assertLess((frame - 1) * frame_ms, start)
                        self.assertLessEqual(start, frame * frame_ms)
                        self.assertLess(frame * frame_ms, end)
                        self.assertLessEqual(end, (frame + 1) * frame_ms)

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

    def test_text_and_names_can_start_with_invisible_characters_and_a_line_break(self):
        self.rename('a', '\u200b\nMilo')
        self.rename('b', '\ufeff\u2028Luma')
        self.say(0, 0, 3, 'a', '\u00a0\nReady?')
        self.say(0, 3, 3, 'b', '\u3000\r\nReady.')
        _, text, cues = self.export()
        expected = [['\u200b Milo: \u00a0 Ready?'], ['\ufeff Luma: \u3000 Ready.']]
        self.assertEqual([lines for _, _, lines in cues], expected)
        self.assertEqual([lines for _, _, lines in parse(text['vtt'], 'vtt')], expected)

    def test_text_that_cannot_be_shown_is_refused(self):
        self.say(0, 0, 6)
        for text in ('bad \ud800', ' \n\t\u200b', '\u00a0\n\ufeff'):
            for field in ('dialogue', 'speaker'):
                with self.subTest(text=ascii(text), field=field):
                    bundle = load_project(self.root)
                    if field == 'dialogue':
                        bundle['shots']['exchange']['audio'][0]['text'] = text
                    else:
                        bundle['characters']['a@1.0.0']['name'] = text
                    self.rejects('SUBTITLES_TEXT', subtitles.dialogue_cues, bundle, scene_id='first-scene')
        self.rename('a', '\u00a0\n\ufeff')
        self.rejects('SUBTITLES_TEXT', self.export)
        self.rename('a', 'Milo')
        self.say(0, 6, 3, 'a', 'bad \ud800')
        self.rejects('SUBTITLES_TEXT', self.export)

    def test_default_ignorables_cannot_stand_alone_in_captions(self):
        self.say(0, 0, 3, None, '\ufe0f')
        self.rejects('SUBTITLES_TEXT', self.export, scene_id='first-scene', include_unattributed=True)
        self.say(0, 3, 3, 'a', '\u2764\ufe0f')
        for name in ('\ufe0f', '\U000e0100', '\u034f\u180b', '\u115f\u3164'):
            with self.subTest(name=ascii(name)):
                self.rename('a', name)
                self.rejects('SUBTITLES_TEXT', self.export)
        self.rename('a', 'Milo\ufe0f')
        _, text, _ = self.export()
        for kind, payload in text.items():
            self.assertEqual(parse(payload, kind)[0][2], ['Milo\ufe0f: \u2764\ufe0f'])

    def test_blank_braille_needs_a_visible_character(self):
        self.say(0, 0, 3, None, '\u2800')
        with self.subTest(field='dialogue'):
            self.rejects('SUBTITLES_TEXT', self.export, scene_id='first-scene', include_unattributed=True)
        self.say(0, 3, 3, 'a', '\u2800\u2801')
        self.rename('a', '\u2800')
        with self.subTest(field='speaker'):
            self.rejects('SUBTITLES_TEXT', self.export)
        self.rename('a', 'Milo')
        _, text, _ = self.export()
        for kind, payload in text.items():
            self.assertEqual(parse(payload, kind)[0][2], ['Milo: \u2800\u2801'])

    def test_sound_without_a_speaker_and_silent_lines(self):
        self.say(0, 0, 3, 'a', 'Hello.', gain=0.25)
        self.say(0, 6, 3, None, 'Door closes')
        self.say(0, 9, 3, 'a', 'Muted.', gain=0)
        result, text, cues = self.export()
        self.assertEqual((len(cues), result['omitted_unattributed'], result['omitted_muted']), (1, 1, 1))
        self.assertIn('Hello.', cues[0][2][0])
        result, text, cues = self.export(scene_id='first-scene', include_unattributed=True)
        self.assertEqual((len(cues), result['omitted_unattributed']), (2, 0))
        self.assertEqual([cue[:2] for cue in cues], [(0, 250), (500, 750)])
        self.assertIn('\nDoor closes\n', text['vtt'])
        self.assertNotIn('Muted.', text['vtt'])

    def test_unattributed_muted_line_is_counted_only_once(self):
        self.say(0, 0, 3)
        self.say(0, 6, 3, None, 'Muted sound effect', gain=0)
        default, _, default_cues = self.export()
        included, _, included_cues = self.export(scene_id='first-scene', include_unattributed=True)
        self.assertEqual((default['omitted_unattributed'], default['omitted_muted']), (1, 0))
        self.assertEqual((included['omitted_unattributed'], included['omitted_muted']), (0, 1))
        self.assertEqual(default_cues, included_cues)
        self.assertEqual(len(included_cues), 1)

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

    def test_cli_usage_errors_are_path_free_json(self):
        command = [sys.executable, str(ROOT / 'scripts' / 'production_subtitles.py')]
        destination = self.home / 'captions'
        base = ['--project', str(self.root), '--destination', str(destination)]
        scene = ['--scene', 'first-scene']
        cases = {
            'missing target': base,
            'conflicting targets': base + scene + ['--shot', 'exchange'],
            'missing value': base + ['--scene'],
            'unexpected path': base + scene + [str(self.home / 'private-argument')],
            'missing required options': scene,
        }
        for case, arguments in cases.items():
            with self.subTest(case=case):
                result = subprocess.run(command + arguments, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, '')
                self.assertNotIn(str(self.home), result.stderr)
                self.assertNotIn('private-argument', result.stderr)
                report = json.loads(result.stderr)
                self.assertIs(report['ok'], False)
                self.assertEqual(report['error']['code'], 'SUBTITLES_USAGE')
                self.assertIn('--help', report['error']['correction'])
        self.assertFalse(destination.exists())

    def test_cli_help_still_prints_usage_to_stdout(self):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'production_subtitles.py'), '--help'],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, '')
        self.assertIn('usage:', result.stdout)
        for option in ('--project', '--scene', '--shot', '--destination'):
            self.assertIn(option, result.stdout)

    def test_cli_oversized_png_error_is_only_path_free_json(self):
        cast = self.read('cast.json')
        image = cast['characters'][0]['components'][1]['drawings']['default']['image']
        path = self.root / image['path']
        png = bytearray(path.read_bytes())
        # Change only the IHDR dimensions and checksum, without allocating a large image.
        struct.pack_into('>II', png, 16, 10000, 10000)
        struct.pack_into('>I', png, 29, zlib.crc32(png[12:29]))
        path.write_bytes(png)
        image['sha256'] = file_hash(path)
        self.write('cast.json', cast)
        destination = self.home / 'out'
        result = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'production_subtitles.py'),
                                 '--project', str(self.root), '--scene', 'first-scene',
                                 '--destination', str(destination)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, '')
        report = json.loads(result.stderr)
        self.assertEqual(report['error']['code'], 'SUBTITLES_PROJECT')
        for directory in (self.home, ROOT, sys.prefix):
            self.assertNotIn(json.dumps(str(directory))[1:-1], result.stderr)
        self.assertFalse(destination.exists())

    def test_decoder_warning_policy_is_local_to_loading(self):
        self.say(0, 0, 3)
        with mock.patch.object(Image, 'MAX_IMAGE_PIXELS', 1200):
            # The fixture's 40 by 40 body would otherwise load despite the warning.
            self.rejects('SUBTITLES_PROJECT', self.export)

        def noisy_load(project):
            warnings.warn(str(project), UserWarning)
            return load_project(project)

        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter('always')
            with mock.patch('production_contracts.load_project', side_effect=noisy_load):
                self.export()
            warnings.warn('after export', UserWarning)
        self.assertEqual([str(item.message) for item in emitted], ['after export'])

    def test_invalid_projects_and_folders(self):
        self.say(0, 0, 3)
        blocker = self.home / 'file'
        blocker.write_text('x', encoding='utf-8')
        self.rejects('SUBTITLES_OUTPUT', subtitles.export_subtitles, self.root, blocker / 'captions',
                     scene_id='first-scene')
        self.rejects('SUBTITLES_OUTPUT', subtitles.export_subtitles, self.root, self.home / 'bad\0name',
                     scene_id='first-scene')
        missing = self.home / 'missing'
        report = self.rejects('SUBTITLES_PROJECT', subtitles.export_subtitles, missing, self.home / 'out', scene_id='x')
        self.assertIn(os.strerror(errno.ENOENT), report['message'])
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

    def test_nested_project_io_error_uses_the_system_reason(self):
        failure = ValueError('secret-field')
        failure.__cause__ = PermissionError(errno.EACCES, str(self.root), str(self.root))
        with mock.patch('production_contracts.load_project', side_effect=failure):
            report = self.rejects('SUBTITLES_PROJECT', subtitles.export_subtitles, self.root, self.home / 'out',
                                  scene_id='first-scene')
        self.assertIn(os.strerror(errno.EACCES), report['message'])

    def test_write_failure_uses_the_system_reason_and_cleans_up(self):
        self.say(0, 0, 3)
        destination = self.home / 'out'
        failure = OSError(errno.ENOSPC, str(self.home), str(destination))
        with mock.patch.object(Path, 'write_bytes', side_effect=failure):
            report = self.rejects('SUBTITLES_OUTPUT', subtitles.export_subtitles, self.root, destination,
                                  scene_id='first-scene')
        self.assertIn(os.strerror(errno.ENOSPC), report['message'])
        self.assertEqual(list(self.home.iterdir()), [self.root])

    def test_cleanup_failure_after_publish_still_reports_success(self):
        self.say(0, 0, 3)
        destination = self.home / 'captions'
        failure = PermissionError(errno.EACCES, os.strerror(errno.EACCES))
        with mock.patch.object(tempfile.TemporaryDirectory, '_rmtree', side_effect=failure) as cleanup:
            code, report = self.command('--project', self.root, '--scene', 'first-scene',
                                        '--destination', destination)
        cleanup.assert_called_once()
        self.assertEqual((code, report['ok']), (0, True))
        self.assertEqual(sorted(path.name for path in destination.iterdir()), ['subtitles.srt', 'subtitles.vtt'])
        for item in report['files']:
            self.assertEqual(item['sha256'], file_hash(destination / item['path']))

    def test_cleanup_failure_preserves_the_write_error_and_no_output(self):
        self.say(0, 0, 3)
        destination = self.home / 'captions'
        write_error = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        cleanup_error = PermissionError(errno.EACCES, os.strerror(errno.EACCES))
        with (
            mock.patch.object(Path, 'write_bytes', side_effect=write_error),
            mock.patch.object(tempfile.TemporaryDirectory, '_rmtree', side_effect=cleanup_error) as cleanup,
        ):
            report = self.rejects('SUBTITLES_OUTPUT', subtitles.export_subtitles, self.root, destination,
                                  scene_id='first-scene')
        cleanup.assert_called_once()
        self.assertIn(os.strerror(errno.ENOSPC), report['message'])
        self.assertFalse(destination.exists())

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
            self.rejects('SUBTITLES_DEPENDENCY', subtitles.export_subtitles, self.root, self.home / 'out',
                         scene_id='x')
            code, report = self.command('--project', self.root, '--scene', 'x', '--destination', self.home / 'out')
        self.assertEqual((code, report['error']['code']), (2, 'SUBTITLES_DEPENDENCY'))

    if os.name == 'posix':  # Windows normalizes .. before lookup and can require privileges for links.
        def test_parent_traversal_through_a_regular_file_is_refused(self):
            self.say(0, 0, 3)
            blocker = self.home / 'file'
            blocker.touch()
            self.rejects('SUBTITLES_OUTPUT', subtitles.export_subtitles, self.root,
                         blocker / '..' / 'captions', scene_id='first-scene')
            self.assertFalse((self.home / 'captions').exists())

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
