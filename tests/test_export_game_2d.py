"""Exercise game-engine atlas metadata against real packages, runs and hostile sources."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

from PIL import Image

from compose_atlas import save_outputs
from fixture_workflow import build_run, small_profile
import export_assets
import export_game_2d
from profile_spec import load_profile
from rig_errors import RigError
from state_catalog import compile_profile

ROOT = Path(__file__).resolve().parents[1]
ASEPRITE, PACKED = 'spritesheet.aseprite.json', 'spritesheet.texturepacker.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in Path(root).rglob('*') if p.is_file()}


def cell_color(row, column):
    return (20 + row * 5, 30 + column * 20, 200, 255)


def atlas(profile):
    """One distinct solid block per used cell, so a wrong rectangle is visible."""
    layout = load_profile(profile)['layout']
    image = Image.new('RGBA', (layout['width'], layout['height']))
    for row, state in enumerate(profile['states']):
        for column in range(state['frames']):
            image.paste(cell_color(row, column), (column * layout['cell_width'] + 2, row * layout['cell_height'] + 2,
                                                  (column + 1) * layout['cell_width'] - 2,
                                                  (row + 1) * layout['cell_height'] - 2))
    return image


def encoded(image, form='PNG', **options):
    stream = io.BytesIO()
    image.save(stream, format=form, **options)
    return stream.getvalue()


def png_chunk(kind, data):
    chunk = kind + data
    return struct.pack('>I', len(data)) + chunk + struct.pack('>I', zlib.crc32(chunk))


def header(width, height):
    return png_chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0))


def custom_profile():
    """Three states with mixed pivots and playback modes."""
    def state(name, durations, **extra):
        return dict(id=name, purpose=name, frames=len(durations), durations=durations, **extra)
    return load_profile({
        'schema_version': 2, 'id': 'custom-v2', 'layout': {'columns': 4, 'cell_width': 33, 'cell_height': 20},
        'states': [state('rest', [40, 70, 90], alignment={'pivot': [.5, .9]}),
                   state('land', [11, 60000], playback={'mode': 'once', 'completion': 'rest'}),
                   state('hold-pose', [100, 200, 300, 400], alignment={'pivot': [0, 1]},
                         playback={'mode': 'hold', 'hold_frame': 2})],
        'events': {'landed': 'land'}})


class ExportCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='hatch-game2d-')
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name).resolve()
        self.source, self.out = self.home / 'source', self.home / 'out'

    def folder(self, profile):
        """A small export folder: profile plus atlas, without a receipt."""
        self.source.mkdir(exist_ok=True)
        (self.source / 'profile.json').write_text(json.dumps(profile), encoding='utf-8')
        (self.source / 'spritesheet.png').write_bytes(encoded(atlas(profile)))
        return self.source

    def documents(self, out=None):
        return [json.loads(((out or self.out) / name).read_bytes()) for name in (ASEPRITE, PACKED)]

    def command(self, *options, source=None, destination=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = export_game_2d.main(['export-aseprite', '--run-dir', str(source or self.source),
                                        '--destination', str(destination or self.out), *options])
        return code, stdout.getvalue(), stderr.getvalue()

    def rejects(self, expected, *options, **paths):
        code, stdout, stderr = self.command(*options, **paths)
        self.assertEqual((code, stdout), (2, ''), stderr)
        report = json.loads(stderr)
        self.assertFalse(report['ok'])
        if isinstance(expected, str):
            expected = (expected,)
        self.assertIn(report['error']['code'], expected)
        self.assertNotIn(self.home.name, stderr)
        self.assertFalse(os.path.lexists(self.out))
        self.assertEqual(list(self.home.glob('.game2d-*')), [])
        return stderr


class MetadataTests(ExportCase):
    def check_against_profile(self, profile, out=None):
        """Resolve every tag and animation the way engines do, down to atlas pixels."""
        aseprite, packed = self.documents(out)
        layout = profile['layout']
        with Image.open((out or self.out) / aseprite['meta']['image']) as opened:
            pixels = opened.convert('RGBA')
        for document in (aseprite, packed):
            self.assertEqual(document['meta']['size'], {'w': pixels.width, 'h': pixels.height})
            self.assertEqual(document['meta']['scale'], '1')
            self.assertEqual(len(document['frames']), sum(s['frames'] for s in profile['states']))
        self.assertEqual(list(aseprite['frames']), [str(i) for i in range(len(aseprite['frames']))])
        self.assertEqual([tag['name'] for tag in aseprite['meta']['frameTags']], [s['id'] for s in profile['states']])
        first = 0
        for row, state in enumerate(profile['states']):
            for column, duration in enumerate(state['durations']):
                cells = (aseprite['frames'][str(first + column)], packed['frames'][f'{state["id"]}/{column:02d}.png'])
                for cell in cells:
                    box = cell['frame']
                    self.assertEqual(cell['duration'], duration)
                    self.assertEqual([box['w'], box['h']], [layout['cell_width'], layout['cell_height']])
                    self.assertEqual(cell['sourceSize'], {'w': box['w'], 'h': box['h']})
                    self.assertEqual(cell['spriteSourceSize'], {'x': 0, 'y': 0, 'w': box['w'], 'h': box['h']})
                    self.assertEqual((cell['rotated'], cell['trimmed']), (False, False))
                    center = (box['x'] + box['w'] // 2, box['y'] + box['h'] // 2)
                    self.assertEqual(pixels.getpixel(center), cell_color(row, column))
            tag = aseprite['meta']['frameTags'][row]
            self.assertEqual(tag['direction'], 'forward')
            if state.get('playback', {}).get('mode', 'loop') != 'hold':
                self.assertEqual((tag['from'], tag['to']), (first, first + state['frames'] - 1))
                self.assertEqual(packed['animations'][state['id']],
                                 [f'{state["id"]}/{column:02d}.png' for column in range(state['frames'])])
            first += state['frames']
        return aseprite, packed

    def test_bare_pet_package_uses_the_codex_contract(self):
        profile = load_profile()
        self.source.mkdir()
        (self.source / 'pet.json').write_text(json.dumps({'id': 'pet', 'displayName': 'Pet', 'description': 'Test.',
                                                          'spritesheetPath': 'spritesheet.webp'}), encoding='utf-8')
        atlas(profile).save(self.source / 'spritesheet.webp', lossless=True, exact=True, method=0)
        before = tree(self.source)
        code, stdout, stderr = self.command()
        self.assertEqual(code, 0, stderr)
        result = json.loads(stdout)
        self.assertEqual((result['source'], result['source_verified'], result['states'], result['frames']),
                         ('pet', False, 9, 57))
        aseprite, _ = self.check_against_profile(profile)
        self.assertEqual(aseprite['meta']['size'], {'w': 1536, 'h': 1872})
        self.assertEqual(aseprite['meta']['slices'], [])
        self.assertEqual(tree(self.source), before)
        self.assertEqual(digest(self.out / 'spritesheet.webp'), before['spritesheet.webp'])
        receipt = json.loads((self.out / 'export-receipt.json').read_bytes())
        self.assertEqual(receipt['files'], result['files'])
        self.assertEqual({name: value for name, value in tree(self.out).items() if name != 'export-receipt.json'},
                         receipt['files'])

    def test_indexed_pet_png(self):
        profile = load_profile()
        self.source.mkdir()
        (self.source / 'pet.json').write_text(json.dumps({'spritesheetPath': 'spritesheet.png'}), encoding='utf-8')
        indexed = atlas(profile).convert('RGB').quantize()
        data = encoded(indexed, transparency=indexed.getpixel((0, 0)))
        (self.source / 'spritesheet.png').write_bytes(data)
        result = export_game_2d.export_aseprite(self.source, self.out)
        self.assertEqual(result['source'], 'pet')
        self.assertEqual((self.out / 'spritesheet.png').read_bytes(), data)
        self.check_against_profile(profile)

    def test_png_transparency_encodings(self):
        profile = custom_profile()
        self.folder(profile)
        for mode, options in [('LA', {}), ('RGB', {'transparency': (0, 0, 0)}), ('L', {'transparency': 0})]:
            with self.subTest(mode=mode):
                data = encoded(atlas(profile).convert(mode), **options)
                (self.source / 'spritesheet.png').write_bytes(data)
                self.assertEqual(export_game_2d.load_source(self.source).payload, data)

    def test_compiled_state_selection_through_the_real_exporter(self):
        profile = compile_profile(states=['idle', 'happy', 'thinking'], cell_width=48, cell_height=52)['profile']
        frames, sheet = self.home / 'run/frames', atlas(profile)
        for row, state in enumerate(profile['states']):
            (frames / state['id']).mkdir(parents=True)
            for column in range(state['frames']):
                sheet.crop((column * 48, row * 52, column * 48 + 48, row * 52 + 52)).save(
                    frames / state['id'] / f'{column:02d}.png')
        profile['export']['formats'] = ['frames', 'atlas']
        export_assets.export_assets(frames, self.source, profile)
        before = tree(self.source)
        for image in ('png', 'webp'):
            out = self.home / image
            result = export_game_2d.export_aseprite(self.source, out, image)
            self.assertEqual((result['source'], result['source_verified']), ('export', True))
            self.assertEqual(result['not_exported'],
                             ['events', 'playback', 'completion', 'interruptible',
                              'reduced_motion_frame', 'texturepacker-once'])
            self.assertEqual(digest(out / ('spritesheet.' + image)), before['spritesheet.' + image])
            self.check_against_profile(load_profile(profile), out)
        self.assertEqual(tree(self.source), before)

    def test_opaque_webp_atlas_round_trips_through_raster_export(self):
        profile = load_profile({
            'schema_version': 2, 'id': 'opaque-tiles',
            'layout': {'columns': 2, 'cell_width': 32, 'cell_height': 32},
            'states': [{'id': 'idle', 'purpose': 'Opaque tiles', 'frames': 2, 'durations': [60, 90]}],
            'export': {'formats': ['atlas'], 'static_state': 'idle'},
        })
        frames = self.home / 'frames'
        (frames / 'idle').mkdir(parents=True)
        for column in range(2):
            Image.new('RGBA', (32, 32), cell_color(0, column)).save(frames / 'idle' / f'{column:02d}.png')
        export_assets.export_assets(frames, self.source, profile)
        original = self.source / 'spritesheet.webp'
        with Image.open(original) as sheet:
            self.assertEqual(sheet.mode, 'RGB')

        code, stdout, stderr = self.command('--image', 'webp')
        self.assertEqual(code, 0, stderr)
        self.assertIs(json.loads(stdout)['source_verified'], True)
        self.assertEqual((self.out / 'spritesheet.webp').read_bytes(), original.read_bytes())
        self.check_against_profile(profile)

    def test_large_png_atlas_round_trips_with_receipt(self):
        profile = load_profile({
            'schema_version': 2, 'id': 'large-tiles',
            'layout': {'columns': 4, 'cell_width': 512, 'cell_height': 512},
            'states': [{'id': f'row-{row}', 'purpose': 'Detailed tiles', 'frames': 4, 'durations': [60] * 4}
                       for row in range(18)],
        })
        width, height = (profile['layout'][key] for key in ('width', 'height'))
        self.source.mkdir()
        (self.source / 'profile.json').write_text(json.dumps(profile), encoding='utf-8')
        original = self.source / 'spritesheet.png'
        # Repeat a band larger than zlib's window to get reproducible high entropy.
        band_size = (width, 32)
        with Image.frombytes('RGBA', band_size, random.Random(0).randbytes(width * 32 * 4)) as band:
            with Image.new('RGBA', (width, height)) as sheet:
                for y in range(0, height, band.height):
                    sheet.paste(band, (0, y))
                save_outputs(sheet, original, None)
        self.assertGreater(original.stat().st_size, 64 * 1024 * 1024)
        receipt = export_assets.write_export_receipt(self.source, profile)

        code, stdout, stderr = self.command()
        self.assertEqual(code, 0, stderr)
        self.assertIs(json.loads(stdout)['source_verified'], True)
        self.assertEqual(digest(self.out / original.name), receipt['files'][original.name])

    def test_playback_modes_and_pivots(self):
        profile = custom_profile()
        self.folder(profile)
        result = export_game_2d.export_aseprite(self.source, self.out)
        self.assertIs(result['source_verified'], False)
        self.assertEqual(result['not_exported'], ['events', 'completion', 'texturepacker-once'])
        aseprite, packed = self.check_against_profile(profile)
        rest, land, hold = aseprite['meta']['frameTags']
        self.assertEqual((rest['from'], rest['to'], land['from'], land['to']), (0, 2, 3, 4))
        self.assertEqual([land.get('repeat'), rest.get('repeat'), hold.get('repeat')], ['1', None, None])
        # A held pose never plays its other frames, though they stay addressable.
        self.assertEqual((hold['from'], hold['to']), (7, 7))
        self.assertEqual(packed['animations']['hold-pose'], ['hold-pose/02.png'])
        whole = {'x': 0, 'y': 0, 'w': 33, 'h': 20}
        self.assertEqual([(item['name'], item['keys']) for item in aseprite['meta']['slices']], [('pivot', [
            {'frame': 0, 'bounds': whole, 'pivot': {'x': 17, 'y': 18}},
            {'frame': 3, 'bounds': {'x': 0, 'y': 0, 'w': 0, 'h': 0}},
            {'frame': 5, 'bounds': whole, 'pivot': {'x': 0, 'y': 20}}])])
        self.assertEqual(packed['frames']['rest/01.png']['pivot'], {'x': .5, 'y': .9})
        self.assertEqual(packed['frames']['rest/01.png']['anchor'], {'x': .5, 'y': .9})
        self.assertNotIn('pivot', packed['frames']['land/00.png'])

    def test_reports_each_omitted_playback_setting(self):
        cases = (
            ('plain loop and hold', {}, {}, []),
            ('empty event rules', {'playback': {'events': {}}}, {}, []),
            ('event mapping', {'events': {'landed': 'land'}}, {}, ['events']),
            ('event rule', {'events': {'landed': 'land'}, 'playback': {'events': {'landed': {'target': 'land'}}}},
             {}, ['events']),
            ('initial state', {'playback': {'initial': 'rest'}}, {}, ['playback']),
            ('cancel state', {'playback': {'cancel_state': 'rest'}}, {}, ['playback']),
            ('queue limit', {'playback': {'queue_limit': 0}}, {}, ['playback']),
            ('interruption limit', {'playback': {'max_consecutive_interruptions': 0}}, {}, ['playback']),
            ('interruptible', {}, {'interruptible': False}, ['interruptible']),
            ('reduced motion', {}, {'reduced_motion_frame': 0}, ['reduced_motion_frame']),
            ('one-shot', {}, {'mode': 'once'}, ['texturepacker-once']),
            ('completion', {}, {'mode': 'once', 'completion': 'rest'}, ['completion', 'texturepacker-once']),
        )
        for label, profile_options, state_playback, expected in cases:
            with self.subTest(label=label):
                profile = custom_profile()
                profile['events'] = {}
                profile.update(profile_options)
                profile['states'][1]['playback'] = state_playback
                self.folder(profile)
                result = export_game_2d.export_aseprite(self.source, self.home / label)
                self.assertEqual(result['not_exported'], expected)

    def test_output_is_deterministic(self):
        self.folder(custom_profile())
        export_game_2d.export_aseprite(self.source, self.out)
        export_game_2d.export_aseprite(self.source, self.home / 'again')
        self.assertEqual(tree(self.out), tree(self.home / 'again'))

    def test_run_needs_current_validation(self):
        run = self.home / 'run'
        build_run(run)
        atlas_path = run / 'final/spritesheet.png'
        before = atlas_path.read_bytes()
        result = export_game_2d.export_aseprite(run, self.home / 'first')
        self.assertEqual((result['source'], result['source_verified'], result['frames']), ('run', True, 6))
        self.assertEqual((self.home / 'first/spritesheet.png').read_bytes(), before)
        self.assertEqual(atlas_path.read_bytes(), before)
        with Image.open(atlas_path) as opened:
            changed = opened.convert('RGBA')
        changed.putpixel((0, 0), (1, 2, 3, 255))
        changed.save(atlas_path)
        self.rejects('GAME2D_RUN', source=run)

    def test_run_payload_replaced_after_validation(self):
        import hatch
        validate = hatch.require_valid
        for member in ('profile.json', 'final/spritesheet.png'):
            with self.subTest(member=member):
                run = self.home / Path(member).stem
                self.out = self.home / (Path(member).stem + '-out')
                build_run(run)
                path = run / member

                def replace_after_gate(*args, **kwargs):
                    validate(*args, **kwargs)
                    if member == 'profile.json':
                        # Same canonical profile, different file hash.
                        path.write_bytes(path.read_bytes() + b' ')
                    else:
                        with Image.open(path) as original:
                            changed = original.convert('RGBA')
                        changed.putpixel((0, 0), (1, 2, 3, 255))
                        changed.save(path)

                with mock.patch.object(hatch, 'require_valid', replace_after_gate):
                    self.rejects('GAME2D_RUN', source=run)

    def test_stale_generation_rejection_leaves_run_intact(self):
        for name in ('decoded/jump.png', 'prompts/rows/jump.md'):
            with self.subTest(name=name):
                run = self.home / Path(name).parent.name
                build_run(run)
                artifact = run / name
                moved = self.home / artifact.name
                artifact.rename(moved)
                try:
                    before = tree(run)
                    self.rejects('GAME2D_RUN', source=run)
                    self.assertEqual(tree(run), before)
                finally:
                    moved.rename(artifact)
                self.assertTrue(export_game_2d.load_source(run).verified)


class CommandTests(ExportCase):
    def run_script(self, script, **environment):
        return subprocess.run([sys.executable, str(ROOT / 'scripts' / script), 'export-aseprite', '--run-dir',
                               str(self.source), '--destination', str(self.out)], capture_output=True, text=True,
                              encoding='utf-8', timeout=120, env=dict(os.environ, **environment))

    def test_both_documented_commands(self):
        self.folder(custom_profile())
        outputs = []
        for script in ('export_assets.py', 'export_game_2d.py'):
            result = self.run_script(script)
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs.append((json.loads(result.stdout), tree(self.out)))
            shutil.rmtree(self.out)
        self.assertEqual(outputs[0], outputs[1])

    def test_missing_pillow_is_a_project_error(self):
        self.folder(custom_profile())
        blocked = self.home / 'blocked'
        blocked.mkdir()
        (blocked / 'PIL.py').write_text("raise ModuleNotFoundError(\"No module named 'PIL'\", name='PIL')\n",
                                        encoding='utf-8')
        path = os.pathsep.join(filter(None, (str(blocked), os.environ.get('PYTHONPATH'))))
        for script in ('export_assets.py', 'export_game_2d.py'):
            result = self.run_script(script, PYTHONPATH=path)
            self.assertEqual((result.returncode, result.stdout), (2, ''), result.stderr)
            self.assertEqual(json.loads(result.stderr)['error']['code'], 'GAME2D_DEPENDENCY')
            self.assertFalse(self.out.exists())


class HostileSourceTests(ExportCase):
    def setUp(self):
        super().setUp()
        self.profile = custom_profile()
        self.folder(self.profile)
        self.atlas = self.source / 'spritesheet.png'
        self.good = self.atlas.read_bytes()

    def test_damaged_or_mismatched_atlases(self):
        size = (self.profile['layout']['width'], self.profile['layout']['height'])
        image = atlas(self.profile)
        end = self.good.rindex(b'IEND') - 4
        flipped = bytearray(self.good)
        flipped[self.good.index(b'IDAT') + 12] ^= 0xff
        cases = {
            'empty': (b'', 'GAME2D_ATLAS_DECODE'),
            'truncated': (self.good[:-40], 'GAME2D_ATLAS_DECODE'),
            'corrupt': (bytes(flipped), 'GAME2D_ATLAS_DECODE'),
            'other type': (encoded(image, 'WEBP', lossless=True), 'GAME2D_ATLAS_DECODE'),
            'wrong size': (encoded(image.crop((0, 0, size[0] - 1, size[1]))), 'GAME2D_ATLAS_SIZE'),
            'no alpha': (encoded(image.convert('RGB')), 'GAME2D_ATLAS_FORMAT'),
            'animated': (encoded(image, save_all=True, append_images=[Image.new('RGBA', size, 'red')]),
                         'GAME2D_ATLAS_FORMAT'),
            'first header lies': (self.good[:8] + header(9, 9) + self.good[8:], 'GAME2D_ATLAS_FORMAT'),
            'second header lies': (self.good[:33] + header(9, 9) + self.good[33:], 'GAME2D_ATLAS_SIZE'),
            'late header': (self.good[:end] + header(9000, 9000) + self.good[end:], 'GAME2D_ATLAS_FORMAT'),
        }
        for name, (payload, code) in cases.items():
            with self.subTest(name):
                self.atlas.write_bytes(payload)
                self.rejects(code)

    def test_png_with_valid_checksums_must_still_decode(self):
        end = self.good.rindex(b'IEND') - 4
        payload = self.good[:33] + png_chunk(b'IDAT', b'not a zlib stream') + self.good[end:]
        with Image.open(io.BytesIO(payload)) as image:
            image.verify()
        self.atlas.write_bytes(payload)
        self.rejects('GAME2D_ATLAS_DECODE')

    def test_bad_documents_do_not_echo_their_content(self):
        text = json.dumps(self.profile)
        cases = {
            'unknown field': (json.dumps(dict(self.profile, secret_field=1)), 'GAME2D_PROFILE'),
            'huge integer': (text.replace('60000', '1' + '0' * 400), 'GAME2D_PROFILE'),
            'wrong types': (json.dumps(dict(self.profile, states=[{'id': ['secret_field']}])), 'GAME2D_PROFILE'),
            'repeated key': ('{"secret_field": 1, "secret_field": 2}', 'GAME2D_JSON'),
            'not finite': (text.replace('60000', 'NaN'), 'GAME2D_JSON'),
            'not an object': ('["secret_field"]', 'GAME2D_JSON'),
            'deep': ('[' * 100000, 'GAME2D_JSON'),
        }
        for name, (payload, code) in cases.items():
            with self.subTest(name):
                (self.source / 'profile.json').write_text(payload, encoding='utf-8')
                self.assertNotIn('secret_field', self.rejects(code))

    def test_pet_manifest_cannot_choose_another_file(self):
        (self.source / 'profile.json').unlink()
        for value in ('../secret.png', 'profile.json', ['spritesheet.png'], None):
            with self.subTest(value=value):
                (self.source / 'pet.json').write_text(json.dumps({'spritesheetPath': value}), encoding='utf-8')
                self.assertNotIn('secret', self.rejects('GAME2D_PET'))
        (self.source / 'pet.json').write_text(json.dumps({'spritesheetPath': 'spritesheet.png'}), encoding='utf-8')
        # The codex-v1 contract applies, and this atlas has another size.
        self.rejects('GAME2D_ATLAS_SIZE')

    def test_receipt_binds_the_consumed_files(self):
        receipt = export_assets.write_export_receipt(self.source, self.profile)
        self.assertTrue(export_game_2d.load_source(self.source).verified)
        for files in ({}, dict(receipt['files'], **{'spritesheet.png': '0' * 64}),
                      dict(receipt['files'], **{'profile.json': None}), ['spritesheet.png']):
            with self.subTest(files=files):
                (self.source / 'export-receipt.json').write_text(json.dumps(dict(receipt, files=files)),
                                                                encoding='utf-8')
                self.rejects('GAME2D_RECEIPT')

    def test_receipt_binds_the_canonical_profile(self):
        receipt = export_assets.write_export_receipt(self.source, self.profile)
        other_profile = dict(self.profile, id='different-profile')
        other_receipt = export_assets.write_export_receipt(self.source, other_profile)
        self.assertEqual(other_receipt['files'], receipt['files'])
        with self.subTest('wrong profile binding'):
            self.rejects('GAME2D_RECEIPT')
        for version in (None, 2, True, 1.0, '1'):
            with self.subTest(version=version):
                invalid = dict(receipt, schema_version=version)
                (self.source / 'export-receipt.json').write_text(json.dumps(invalid), encoding='utf-8')
                self.rejects('GAME2D_RECEIPT')

    def test_missing_sources_and_limits(self):
        self.rejects('GAME2D_ATLAS_MISSING', '--image', 'webp')
        self.rejects('GAME2D_SOURCE', source=self.home / 'absent')
        with self.atlas.open('r+b') as stream:
            stream.truncate(64 * 1024 * 1024 + 1)
        self.rejects('GAME2D_LIMIT')
        self.atlas.unlink()
        self.rejects('GAME2D_ATLAS_MISSING')
        self.atlas.mkdir()
        self.rejects('GAME2D_INPUT')
        (self.source / 'profile.json').unlink()
        self.rejects('GAME2D_SOURCE')

    def test_destination_is_new_and_separate(self):
        before = tree(self.source)
        self.rejects('GAME2D_DESTINATION', destination=self.source / 'nested')
        self.rejects('GAME2D_DESTINATION', destination=self.source)
        occupied = self.home / 'occupied'
        occupied.mkdir()
        self.rejects('GAME2D_DESTINATION', destination=occupied)
        self.assertEqual(list(occupied.iterdir()), [])
        blocked = self.home / 'file'
        blocked.write_bytes(b'kept')
        self.rejects('GAME2D_OUTPUT', destination=blocked / 'out')
        self.assertEqual(blocked.read_bytes(), b'kept')
        self.assertEqual(tree(self.source), before)

    def test_destination_under_source_alias(self):
        alias = self.home / self.source.name.upper()
        target = alias / 'missing' / 'engine'
        if alias.exists():
            self.assertTrue(alias.samefile(self.source))
            self.rejects('GAME2D_DESTINATION', destination=target)
        else:
            # Simulate case-insensitive lookup while preserving the spelling.
            stat = Path.stat

            def alias_stat(path, *args, **kwargs):
                return stat(self.source if path == alias else path, *args, **kwargs)

            with mock.patch.object(Path, 'stat', alias_stat):
                self.rejects('GAME2D_DESTINATION', destination=target)
        self.assertFalse(target.parent.exists())

    def test_racing_destination_is_kept(self):
        import atomic_publish
        publish = atomic_publish._rename_no_replace

        def race(stage, destination):
            Path(destination).mkdir()
            publish(stage, destination)
        with mock.patch.object(atomic_publish, '_rename_no_replace', race):
            code, _, stderr = self.command()
        self.assertEqual((code, json.loads(stderr)['error']['code']), (2, 'GAME2D_OUTPUT'))
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertEqual(list(self.home.glob('.game2d-*')), [])

    def test_legacy_resolve_error_is_a_path_free_diagnostic(self):
        resolve = Path.resolve
        for option, path in (('source', self.source), ('destination', self.out)):
            with self.subTest(option=option):
                def resolve_with_loop(candidate, *args, **kwargs):
                    if candidate == path:
                        raise RuntimeError(f'Symlink loop from {candidate}')
                    return resolve(candidate, *args, **kwargs)

                with mock.patch.object(Path, 'resolve', resolve_with_loop):
                    self.rejects('GAME2D_PATH', **{option: path})
                    if option == 'source':
                        with self.assertRaises(RigError) as raised:
                            export_game_2d.load_source(path)
                        self.assertEqual(raised.exception.report['code'], 'GAME2D_PATH')
                        self.assertNotIn(self.home.name, json.dumps(raised.exception.report))

    if os.name != 'nt':
        # Defined only where links need no extra privilege; the delivery gate allows no skip.
        def test_linked_members_are_refused(self):
            for name in ('spritesheet.png', 'profile.json'):
                with self.subTest(name):
                    path, moved = self.source / name, self.home / name
                    path.rename(moved)
                    path.symlink_to(moved)
                    self.rejects('GAME2D_INPUT')
                    path.unlink()
                    moved.rename(path)

        def test_looping_paths_are_refused(self):
            loop = self.home / 'loop'
            loop.symlink_to(loop.name)
            with self.subTest(option='--run-dir'):
                self.rejects(('GAME2D_PATH', 'GAME2D_SOURCE'), source=loop)
            with self.subTest(option='--destination'):
                self.rejects(('GAME2D_PATH', 'GAME2D_OUTPUT'), destination=loop / 'out')

        def test_looping_source_members_are_refused(self):
            for name in ('spritesheet.png', 'profile.json', 'export-receipt.json'):
                with self.subTest(name=name):
                    path = self.source / name
                    path.unlink(missing_ok=True)
                    path.symlink_to(name)
                    self.rejects('GAME2D_INPUT')
                    path.unlink()
                    self.folder(self.profile)

        def test_looping_run_artifact_is_refused(self):
            run = self.home / 'run'
            build_run(run)
            decoded = run / 'decoded/base.png'
            decoded.unlink()
            decoded.symlink_to(decoded.name)
            self.rejects('GAME2D_RUN', source=run)


if __name__ == '__main__':
    unittest.main()
