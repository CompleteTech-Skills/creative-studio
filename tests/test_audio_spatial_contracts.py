import copy
import json
import os
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))


def scene():
    return {'schema_version': 1, 'kind': 'spatial-audio-scene',
            'units': {'distance': 'm', 'time': 's', 'up_axis': '+Y'},
            'sample_rate': 48000, 'output_mode': 'binaural_hrtf',
            'listener': [{'time_s': 0, 'position': [0, 0, 0],
                          'forward': [0, 0, -1], 'up': [0, 1, 0]}],
            'emitters': [{'id': 'source', 'wav_ref': 'source.wav', 'gain_db': 0,
                          'ref_distance_m': 1, 'rolloff': 1, 'air_absorption': 0,
                          'doppler_scale': 1, 'trajectory': [
                              {'time_s': 0, 'position': [0, 0, 1]},
                              {'time_s': 1, 'position': [1, 0, 1]}]}]}


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        with wave.open(str(self.root / 'source.wav'), 'wb') as f:
            f.setparams((1, 2, 48000, 0, 'NONE', 'not compressed'))
            f.writeframes(b'\0\0' * 16)

    def validate(self, value):
        from audio_spatial_contracts import validate_scene
        return validate_scene(value, self.root)

    def test_moving_source_and_stationary_listener(self):
        self.assertEqual(self.validate(scene())['output_mode'], 'binaural_hrtf')
        for mode in ('stereo_vbap', 'ambisonics_foa'):
            value = scene(); value['output_mode'] = mode
            self.assertEqual(self.validate(value)['output_mode'], mode)

    def test_invalid_scenes(self):
        cases = []
        def altered(change):
            value = scene(); change(value); cases.append(value)
        altered(lambda x: x['emitters'][0]['trajectory'][1].update(time_s=0))
        altered(lambda x: x['listener'].append(copy.deepcopy(x['listener'][0])))
        altered(lambda x: x['listener'][0].update(up=[0, 0, 2]))
        altered(lambda x: x['listener'][0].update(forward=[0, 0, 0]))
        altered(lambda x: x.update(sample_rate=12345))
        altered(lambda x: x['emitters'][0].update(ref_distance_m=0))
        altered(lambda x: x['emitters'][0].update(gain_db=float('nan')))
        altered(lambda x: x['emitters'][0].update(wav_ref='../source.wav'))
        altered(lambda x: x['units'].update(up_axis='+Z'))
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.validate(value)

    def test_failed_decode(self):
        (self.root / 'source.wav').write_bytes(b'not a wave')
        with self.assertRaises(ValueError):
            self.validate(scene())

    def test_aggregate_wav_limit_checked_before_decoding(self):
        import audio_spatial_contracts as contracts

        value = scene()
        value['emitters'].append(dict(value['emitters'][0], id='second'))
        size = (self.root / 'source.wav').stat().st_size
        with patch.object(contracts, 'MAX_TOTAL_WAV_BYTES', 2 * size):
            self.assertTrue(self.validate(value)['valid'])

        for limit, expected_reads in ((size - 1, 0), (size, 1), (2 * size - 1, 1)):
            with self.subTest(limit=limit), patch.object(contracts, 'MAX_TOTAL_WAV_BYTES', limit):
                with patch.object(contracts, '_PCMReader', wraps=contracts._PCMReader) as reader:
                    with self.assertRaisesRegex(ValueError, 'aggregate WAV size exceeds limit'):
                        self.validate(value)
                    self.assertEqual(reader.call_count, expected_reads)

    def test_wav_references_must_have_portable_distinct_paths(self):
        for first, second, valid in (
            ('Voice.wav', 'Voice.wav', True),
            ('Dir/one.wav', 'Dir/two.wav', True),
            ('Voice.wav', 'voice.wav', False),
            ('\u1fb7.wav', '\u1fbc\u0342.wav', False),
            ('\u1fbc\u0342.wav', '\u1fb7.wav', False),
            ('\u1fb7/one.wav', '\u1fbc\u0342/two.wav', False),
            ('dir/\u1fb7.wav', 'dir/\u1fbc\u0342.wav', False),
            ('\u1fb7.wav', '\u1fbc\u0342.wav/nested.wav', False),
            ('\u1fb7/one.wav', '\u1fb7/two.wav', True),
            ('Dir/one.wav', 'dir/two.wav', False),
            ('Voice.wav', 'Voice.wav/nested.wav', False),
            ('Voice.wav/nested.wav', 'Voice.wav', False),
            ('Voice.wav', 'VOICE.wav/nested.wav', False),
            ('VOICE.wav/nested.wav', 'Voice.wav', False),
        ):
            with self.subTest(first=first, second=second):
                value = scene()
                value['emitters'][0]['wav_ref'] = first
                other = copy.deepcopy(value['emitters'][0])
                other.update(id='second', wav_ref=second)
                value['emitters'].append(other)
                with patch('audio_spatial_contracts._wav', return_value=1):
                    if valid:
                        self.assertTrue(self.validate(value)['valid'])
                    else:
                        with self.assertRaisesRegex(ValueError, 'collision'):
                            self.validate(value)

    def test_single_wav_reference_matches_stored_case(self):
        # Lookup succeeds as on a case-insensitive volume. Simulate the
        # spellings returned by directory enumeration independently.
        folder = self.root / 'Café'
        folder.mkdir()
        (self.root / 'source.wav').rename(folder / 'source.wav')
        value = scene()
        value['emitters'][0]['wav_ref'] = 'Café/source.wav'
        for directory, filename, valid in (
            ('Cafe\u0301', 'source.wav', True),
            ('café', 'source.wav', False),
            ('Café', 'Source.wav', False),
        ):
            with self.subTest(directory=directory, filename=filename):
                with patch('os.scandir') as scan:
                    scan.return_value.__enter__.side_effect = [
                        [Path(directory)], [Path(filename)]]
                    if valid:
                        self.assertTrue(self.validate(value)['valid'])
                    else:
                        with self.assertRaisesRegex(ValueError, 'spelling'):
                            self.validate(value)

    if hasattr(os, 'mkfifo'):
        def test_cli_rejects_idle_scene_pipe(self):
            pipe = self.root / 'pipe'
            os.mkfifo(pipe)
            paths = [pipe]
            link = self.root / 'scene.json'
            try:
                link.symlink_to(pipe)
            except (OSError, NotImplementedError):
                pass
            else:
                paths.append(link)
            for path in paths:
                with self.subTest(path=path):
                    result = subprocess.run(
                        [sys.executable, '-S', str(ROOT / 'scripts/audio_spatial.py'),
                         'validate', '--file', str(path)],
                        capture_output=True, text=True, timeout=5)
                    self.assertEqual(result.returncode, 1)
                    self.assertIn('regular file', result.stderr)
                    self.assertNotIn('Traceback', result.stderr)

    def test_fifo_test_is_absent_without_mkfifo(self):
        code = ("import os, runpy, unittest; os.__dict__.pop('mkfifo', None); "
                "m = runpy.run_path(" + repr(str(Path(__file__).resolve())) + "); "
                "assert 'test_cli_rejects_idle_scene_pipe' not in "
                "unittest.defaultTestLoader.getTestCaseNames(m['SpatialTests'])")
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def check_symlink_loop(self):
        source = self.root / 'source.wav'
        source.unlink()
        try:
            source.symlink_to('source.wav')
        except (OSError, NotImplementedError):
            # Exercise the same resolution failure when link creation is denied.
            original = Path.resolve
            def resolve(path, *args, **kwargs):
                if path == source:
                    raise RuntimeError('symlink loop')
                return original(path, *args, **kwargs)
            source.touch()
            with patch.object(Path, 'resolve', resolve):
                with self.assertRaisesRegex(ValueError, 'cannot decode WAV'):
                    self.validate(scene())
            return
        spec = self.root / 'scene.json'
        spec.write_text(json.dumps(scene()))
        result = subprocess.run(
            [sys.executable, '-S', str(ROOT / 'scripts/audio_spatial.py'),
             'validate', '--file', str(spec)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('validation failed:', result.stderr)
        self.assertNotIn('Traceback', result.stderr)

    def test_cli_rejects_symlink_loop_cleanly(self):
        self.check_symlink_loop()

    def test_symlink_loop_when_link_creation_is_unavailable(self):
        with patch.object(Path, 'symlink_to', side_effect=OSError('unavailable')):
            self.check_symlink_loop()

    def check_wav_rejects_unresolvable_symlink(self, target):
        link = self.root / 'take.wav'
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            # Verify strict resolution is requested even without symlink support.
            link.write_bytes((self.root / 'source.wav').read_bytes())
            original = Path.resolve
            def resolve(path, *args, **kwargs):
                if path == link and kwargs.get('strict'):
                    raise FileNotFoundError('missing component')
                return original(path, *args, **kwargs)
            context = patch.object(Path, 'resolve', resolve)
        else:
            from contextlib import nullcontext
            context = nullcontext()
        value = scene()
        value['emitters'][0]['wav_ref'] = 'take.wav'
        with context, self.assertRaisesRegex(ValueError, 'cannot decode WAV'):
            self.validate(value)

    def test_wav_rejects_dangling_symlink(self):
        self.check_wav_rejects_unresolvable_symlink('absent.wav')

    def test_missing_target_when_link_creation_is_unavailable(self):
        with patch.object(Path, 'symlink_to', side_effect=OSError('unavailable')):
            self.check_wav_rejects_unresolvable_symlink('absent.wav')

    if os.name == 'posix':
        def test_wav_rejects_missing_component_in_symlink_target(self):
            # Windows can collapse missing/.. before checking the filesystem.
            self.check_wav_rejects_unresolvable_symlink('missing/../source.wav')

        def test_wav_rejects_regular_file_before_parent_in_link_target(self):
            link = self.root / 'take.wav'
            try:
                link.symlink_to('source.wav/../source.wav')
            except (OSError, NotImplementedError):
                self.test_wav_rejects_different_resolved_file()
                return
            value = scene()
            value['emitters'][0]['wav_ref'] = link.name
            with self.assertRaisesRegex(ValueError, 'cannot decode WAV'):
                self.validate(value)

    def test_wav_rejects_different_resolved_file(self):
        other = self.root / 'other.wav'
        other.write_bytes((self.root / 'source.wav').read_bytes())
        original = Path.resolve
        def resolve(path, *args, **kwargs):
            if path.name == 'source.wav':
                return other
            return original(path, *args, **kwargs)
        with patch.object(Path, 'resolve', resolve), self.assertRaises(ValueError):
            self.validate(scene())

    def write_extensible_pcm(self, bits, valid_bits, cb_size=22, extra=b''):
        width = (bits + 7) // 8
        fmt = struct.pack('<HHIIHHHHI16s', wave.WAVE_FORMAT_EXTENSIBLE, 1,
                          48000, 48000 * width, width, bits, cb_size, valid_bits,
                          4, wave.KSDATAFORMAT_SUBTYPE_PCM) + extra
        body = b'WAVEfmt ' + struct.pack('<I', len(fmt)) + fmt
        body += b'data' + struct.pack('<I', width) + bytes(width) + bytes(width % 2)
        (self.root / 'source.wav').write_bytes(
            b'RIFF' + struct.pack('<I', len(body)) + body)

    def test_extensible_pcm_extension_size(self):
        for cb_size in (0, 21, 23, 65535):
            with self.subTest(cb_size=cb_size):
                self.write_extensible_pcm(16, 16, cb_size)
                with self.assertRaisesRegex(ValueError, 'extension size'):
                    self.validate(scene())
        for cb_size, extra in ((22, b''), (22, bytes(2)), (24, bytes(2))):
            with self.subTest(cb_size=cb_size, extra=extra):
                self.write_extensible_pcm(16, 16, cb_size, extra)
                self.assertTrue(self.validate(scene())['valid'])

    def test_extensible_pcm_container_requires_whole_bytes(self):
        # Both headers describe one three-byte frame with 20 valid bits.
        self.write_extensible_pcm(24, 20)
        self.assertTrue(self.validate(scene())['valid'])
        self.write_extensible_pcm(20, 20)
        with self.assertRaisesRegex(ValueError, 'whole bytes'):
            self.validate(scene())

    def test_extensible_pcm_valid_bits_fit_container(self):
        for bits, valid_bits in ((16, 24), (32, 24), (16, 16), (32, 33)):
            with self.subTest(bits=bits, valid_bits=valid_bits):
                self.write_extensible_pcm(bits, valid_bits)
                if valid_bits > bits:
                    with self.assertRaisesRegex(ValueError, 'valid bits'):
                        self.validate(scene())
                else:
                    self.assertTrue(self.validate(scene())['valid'])

    def test_pcm_byte_rate_matches_sample_rate_and_block_alignment(self):
        path = self.root / 'source.wav'
        for extensible, expected in ((False, 96000), (True, 144000)):
            if extensible:
                self.write_extensible_pcm(24, 20)
            self.assertTrue(self.validate(scene())['valid'])
            data = bytearray(path.read_bytes())
            self.assertEqual(struct.unpack_from('<I', data, 28)[0], expected)
            for byte_rate in (0, expected - 1, expected + 1):
                with self.subTest(extensible=extensible, byte_rate=byte_rate):
                    struct.pack_into('<I', data, 28, byte_rate)
                    path.write_bytes(data)
                    with self.assertRaisesRegex(ValueError, 'byte rate'):
                        self.validate(scene())

    def test_pcm_data_must_contain_complete_frames(self):
        def make_wav(data, declared, alignment):
            fmt = struct.pack('<HHIIHH', 1, 2, 48000, 48000 * alignment, alignment, 16)
            body = b'WAVEfmt ' + struct.pack('<I', len(fmt)) + fmt
            body += b'data' + struct.pack('<I', declared) + data
            return b'RIFF' + struct.pack('<I', len(body)) + body

        (self.root / 'source.wav').write_bytes(make_wav(bytes(4), 4, 4))
        self.assertTrue(self.validate(scene())['valid'])
        for size, declared, alignment in ((6, 6, 4), (4, 8, 4), (4, 4, 8), (8, 8, 2)):
            with self.subTest(size=size, declared=declared, alignment=alignment):
                (self.root / 'source.wav').write_bytes(make_wav(bytes(size), declared, alignment))
                with self.assertRaises(ValueError):
                    self.validate(scene())

    def test_cli_rejects_chunk_outside_riff_cleanly(self):
        spec = self.root / 'scene.json'
        spec.write_text(json.dumps(scene()))
        (self.root / 'source.wav').write_bytes(
            b'RIFF' + struct.pack('<I', 12) + b'WAVEJUNK' + struct.pack('<I', 100))
        result = subprocess.run(
            [sys.executable, '-S', str(ROOT / 'scripts/audio_spatial.py'),
             'validate', '--file', str(spec)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('validation failed:', result.stderr)
        self.assertNotIn('Traceback', result.stderr)

    def test_cli_rejects_duplicate_json_keys(self):
        spec = self.root / 'scene.json'
        raw = json.dumps(scene())
        for key, extra in (
            ('output_mode', '"output_mode": "stereo_vbap"'),
            ('wav_ref', '"wav_ref": "../missing.wav"'),
            ('time_s', r'"time\u005fs": 0'),
        ):
            with self.subTest(key=key):
                field = f'"{key}":'
                spec.write_text(raw.replace(field, f'{extra}, {field}', 1), encoding='utf-8')
                result = subprocess.run(
                    [sys.executable, '-S', str(ROOT / 'scripts/audio_spatial.py'),
                     'validate', '--file', str(spec)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertEqual(result.stdout, '')
                self.assertIn(f'Duplicate JSON key: {key}', result.stderr)
                self.assertNotIn('Traceback', result.stderr)

    def run_scene_json(self, raw):
        spec = self.root / 'scene.json'
        spec.write_text(raw, encoding='utf-8')
        return subprocess.run(
            [sys.executable, '-S', str(ROOT / 'scripts/audio_spatial.py'),
             'validate', '--file', str(spec)], capture_output=True, text=True)

    def test_cli_accepts_schema_integers_in_decimal_and_exponent_form(self):
        from jsonschema import Draft202012Validator
        from audio_spatial_contracts import schemas

        validator = Draft202012Validator(schemas()['spatial-audio-scene.schema.json'])
        for field, token in (
            ('schema_version', '1.0'), ('schema_version', '10e-1'),
            ('sample_rate', '48000.0'), ('sample_rate', '4.8e4'),
        ):
            with self.subTest(field=field, token=token):
                raw = json.dumps(dict(scene(), **{field: 'number'})).replace('"number"', token)
                value = json.loads(raw)
                validator.validate(value)
                result = self.run_scene_json(raw)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(json.loads(result.stdout)['valid'])
                self.assertTrue(self.validate(value)['valid'])

    def test_cli_rejects_invalid_schema_integers(self):
        for field, near in (('schema_version', '1.00000000000000001'),
                            ('sample_rate', '48000.000000000001')):
            raw = json.dumps(dict(scene(), **{field: 'number'}))
            for token in ('true', 'NaN', '1e400', '2.0', near):
                with self.subTest(field=field, token=token):
                    result = self.run_scene_json(raw.replace('"number"', token))
                    self.assertEqual(result.returncode, 1, result.stdout)
                    self.assertIn('validation failed:', result.stderr)
                    self.assertNotIn('Traceback', result.stderr)

    def test_cli_accepts_rounded_numbers_inside_bounds(self):
        raw = json.dumps(scene())
        for original, replacement in (
            ('"gain_db": 0', '"gain_db": 0.99999999999999999'),
            ('"position": [0,', '"position": [-1.00000000000000001,'),
            ('"forward": [0, 0, -1]', '"forward": [0, 0, -1e-400]'),
            ('"up": [0, 1, 0]', '"up": [0, 1.00000000000000001, 0]'),
            ('"ref_distance_m": 1', '"ref_distance_m": 1e-400'),
            ('"rolloff": 1', '"rolloff": 1e-400'),
            ('"air_absorption": 0', '"air_absorption": 1e-400'),
            ('"doppler_scale": 1', '"doppler_scale": 1e-400'),
            ('"time_s": 0', '"time_s": 1e-400'),
            ('"time_s": 1', '"time_s": 86399.999999999999'),
        ):
            with self.subTest(replacement=replacement):
                self.assertIn(original, raw)
                result = self.run_scene_json(raw.replace(original, replacement, 1))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(json.loads(result.stdout)['valid'])

    def test_cli_orders_rounded_sample_times_exactly(self):
        for track in ('listener', 'trajectory'):
            value = scene()
            samples = value['listener'] if track == 'listener' else value['emitters'][0]['trajectory']
            samples[:] = [dict(samples[0], time_s=key) for key in ('first', 'second')]
            raw = json.dumps(value)
            for first, second, valid in (
                ('0', '1e-400', True),
                ('0.99999999999999999', '1', True),
                ('0.50000000000000001', '0.50000000000000002', True),
                ('86399.999999999999', '86400.0', True),
                ('0.50000000000000002', '0.50000000000000001', False),
                ('1.00000000000000001', '1', False),
                ('1e-400', '10e-401', False),
            ):
                with self.subTest(track=track, first=first, second=second):
                    result = self.run_scene_json(raw.replace('"first"', first).replace('"second"', second))
                    if valid:
                        self.assertEqual(result.returncode, 0, result.stderr)
                    else:
                        self.assertEqual(result.returncode, 1, result.stdout)
                        self.assertIn('increase strictly', result.stderr)
                        self.assertNotIn('Traceback', result.stderr)

    def test_cli_rejects_unsupported_numbers_cleanly(self):
        raw = json.dumps(scene())
        for token in ('true', 'NaN', '1e400', '1e9999999999999999999999'):
            with self.subTest(token=token):
                result = self.run_scene_json(raw.replace('"gain_db": 0', f'"gain_db": {token}'))
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertEqual(result.stdout, '')
                self.assertIn('validation failed:', result.stderr)
                self.assertNotIn('Traceback', result.stderr)

    def test_cli_rejects_numbers_rounded_onto_bounds(self):
        value = scene()
        value['emitters'][0]['rolloff'] = 0.0
        value['emitters'][0]['trajectory'][-1]['time_s'] = 86400.0
        raw = json.dumps(value)
        result = self.run_scene_json(raw)
        self.assertEqual(result.returncode, 0, result.stderr)

        # Insert the original decimal tokens without rounding them in the test.
        for field, boundary, outside in (
            ('ref_distance_m', '1', '-1e-400'),
            ('ref_distance_m', '1', '0.0'),
            ('rolloff', '0.0', '-1e-400'),
            ('air_absorption', '0', '-1e-400'),
            ('doppler_scale', '1', '-1e-400'),
            ('time_s', '0', '-1e-400'),
            ('time_s', '86400.0', '86400.000000000001'),
        ):
            with self.subTest(field=field, outside=outside):
                payload = raw.replace(f'"{field}": {boundary}', f'"{field}": {outside}', 1)
                result = self.run_scene_json(payload)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertEqual(result.stdout, '')
                self.assertIn(f'validation failed: {field}', result.stderr)
                self.assertNotIn('Traceback', result.stderr)

    def test_cli_without_site_packages(self):
        spec = self.root / 'scene.json'; spec.write_text(json.dumps(scene()))
        command = [sys.executable, '-S', str(ROOT / 'scripts/audio_spatial.py')]
        result = subprocess.run(command + ['validate', '--file', str(spec)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['output_mode'], 'binaural_hrtf')
        (self.root / 'source.wav').write_bytes(b'bad')
        result = subprocess.run(command + ['validate', '--file', str(spec)], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn('Traceback', result.stderr)

if __name__ == '__main__':
    unittest.main()
