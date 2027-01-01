"""Focused offline tests for deterministic multi-engine MIDI arrangement rendering."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import midi_contracts as mc
import midi_synth

DUMMY_SHA = '0' * 64


def _file_ref(path: str, size: int = 128) -> dict:
    return {'path': path, 'sha256': DUMMY_SHA, 'bytes': size}


def _envelope(attack: float = 0.01, decay: float = 0.02, sustain: float = 0.8, release: float = 0.05) -> dict:
    return {
        'attack_s': attack,
        'decay_s': decay,
        'sustain_level': sustain,
        'release_s': release,
    }


def _base_patch(patch_id: str, engine: str, *, max_voices: int = 4, velocity_sensitivity: float = 0.0,
                a4_hz: float | None = 440.0, envelope: dict | None = None,
                filt: dict | None = None, **engine_settings) -> dict:
    patch = {
        'schema_version': 1,
        'kind': mc.PATCH,
        'id': patch_id,
        'version': '1.0.0',
        'conventions': dict(mc.CONVENTIONS[mc.PATCH]),
        'engine': engine,
        'max_voices': max_voices,
        'velocity_sensitivity': velocity_sensitivity,
        'a4_hz': None if engine == mc.DRUMS else a4_hz,
        'envelope': None if engine == mc.DRUMS else (envelope if envelope is not None else _envelope()),
        'filter': filt if engine == mc.SUBTRACTIVE else None,
        'additive': None,
        'two_op_fm': None,
        'subtractive_svf': None,
        'karplus_strong': None,
        'drum_kit': None,
        'extensions': [],
    }
    patch[engine] = engine_settings[engine]
    return mc.validate_contract(patch)


def _additive_patch(patch_id: str = 'add', *, max_voices: int = 4, release: float = 0.05,
                    attack: float = 0.01, decay: float = 0.02, sustain: float = 0.8,
                    partials: list[dict] | None = None, velocity_sensitivity: float = 0.0) -> dict:
    return _base_patch(
        patch_id,
        mc.ADDITIVE,
        max_voices=max_voices,
        velocity_sensitivity=velocity_sensitivity,
        envelope=_envelope(attack=attack, decay=decay, sustain=sustain, release=release),
        additive={'partials': partials or [{'ratio': 1, 'level': 1.0}]},
    )


def _fm_patch(patch_id: str = 'fm', *, max_voices: int = 4, modulator_ratio: float = 2.0,
              modulation_index: float = 1.0, release: float = 0.05) -> dict:
    return _base_patch(
        patch_id,
        mc.FM,
        max_voices=max_voices,
        envelope=_envelope(release=release),
        two_op_fm={'modulator_ratio': modulator_ratio, 'modulation_index': modulation_index},
    )


def _subtractive_patch(patch_id: str = 'sub', *, waveform: str = 'saw', cutoff_hz: float = 3000.0,
                       resonance_q: float = 0.7071, max_voices: int = 4, release: float = 0.05) -> dict:
    return _base_patch(
        patch_id,
        mc.SUBTRACTIVE,
        max_voices=max_voices,
        envelope=_envelope(release=release),
        filt={'cutoff_hz': cutoff_hz, 'resonance_q': resonance_q},
        subtractive_svf={'waveform': waveform},
    )


def _pluck_patch(patch_id: str = 'pluck', *, ring_s: float = 0.4, brightness: float = 0.5,
                 max_voices: int = 4, release: float = 0.05) -> dict:
    return _base_patch(
        patch_id,
        mc.STRING,
        max_voices=max_voices,
        envelope=_envelope(release=release),
        karplus_strong={'ring_s': ring_s, 'brightness': brightness},
    )


def _drum_patch(patch_id: str = 'drums', *, max_voices: int = 4,
                kick_decay_s: float = 0.15, snare_decay_s: float = 0.12,
                hihat_decay_s: float = 0.08) -> dict:
    return _base_patch(
        patch_id,
        mc.DRUMS,
        max_voices=max_voices,
        drum_kit={
            'drums': [
                {
                    'pitch': 36,
                    'sound': 'kick',
                    'tone': {'start_hz': 160.0, 'end_hz': 50.0, 'sweep_s': 0.08},
                    'decay_s': kick_decay_s,
                    'gain_db': 0.0,
                },
                {
                    'pitch': 38,
                    'sound': 'snare',
                    'tone': {'start_hz': 220.0, 'end_hz': 120.0, 'sweep_s': 0.05},
                    'decay_s': snare_decay_s,
                    'gain_db': -3.0,
                },
                {
                    'pitch': 42,
                    'sound': 'hihat',
                    'tone': None,
                    'decay_s': hihat_decay_s,
                    'gain_db': -6.0,
                },
            ]
        },
    )


def _sequence(tracks: list[dict], *, length_ticks: int = 960, ppqn: int = 480,
              tempo_events: list[dict] | None = None, seq_id: str = 'seq') -> dict:
    seq = {
        'schema_version': 1,
        'kind': mc.SEQUENCE,
        'id': seq_id,
        'version': '1.0.0',
        'conventions': dict(mc.CONVENTIONS[mc.SEQUENCE]),
        'ppqn': ppqn,
        'length_ticks': length_ticks,
        'tempo_events': tempo_events or [{'tick': 0, 'bpm': 120}],
        'time_signatures': [{'tick': 0, 'numerator': 4, 'denominator': 4}],
        'keys': [],
        'tracks': tracks,
        'beat_grid': None,
        'extensions': [],
    }
    return mc.validate_contract(seq)


def _track(track_id: str, notes: list[dict]) -> dict:
    return {
        'id': track_id,
        'name': track_id,
        'notes': notes,
        'controls': [],
        'programs': [],
    }


def _note(tick: int, duration_ticks: int, pitch: int, *, channel: int = 0, velocity: int = 127) -> dict:
    return {
        'tick': tick,
        'duration_ticks': duration_ticks,
        'channel': channel,
        'pitch': pitch,
        'velocity': velocity,
    }


def _arrangement(parts: list[dict], *, sample_rate: int = 16000, sample_format: str = 'int16',
                 ending: str = mc.RING_OUT, peak_dbfs: float | None = -1.0,
                 seed: int = 42, arr_id: str = 'arr') -> dict:
    arr = {
        'schema_version': 1,
        'kind': mc.ARRANGEMENT,
        'id': arr_id,
        'version': '1.0.0',
        'conventions': dict(mc.CONVENTIONS[mc.ARRANGEMENT]),
        'sequence': _file_ref('sequence.json'),
        'parts': parts,
        'sample_rate': sample_rate,
        'sample_format': sample_format,
        'output_mode': 'stereo',
        'ending': ending,
        'peak_dbfs': peak_dbfs,
        'seed': seed,
        'extensions': [],
    }
    return mc.validate_contract(arr)


def _part(track_id: str, patch_path: str, *, channel: int | None = None,
          gain_db: float = 0.0, pan: float = 0.0) -> dict:
    return {
        'track': track_id,
        'channel': channel,
        'patch': _file_ref(patch_path),
        'gain_db': gain_db,
        'pan': pan,
    }


def _read_pcm16_wav(path: Path) -> tuple[dict, np.ndarray]:
    with wave.open(str(path), 'rb') as wf:
        params = {
            'channels': wf.getnchannels(),
            'sample_width': wf.getsampwidth(),
            'sample_rate': wf.getframerate(),
            'frames': wf.getnframes(),
        }
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype='<i2').reshape(-1, params['channels'])
    return params, samples


class MidiSynthTest(unittest.TestCase):
    def test_pluck_envelope_follows_note_off_not_ring_time(self):
        rate = 16000
        arr = _arrangement([_part('t', 'p.json', pan=-1.0)],
                           sample_rate=rate, sample_format='float32', peak_dbfs=None)
        def render(duration, ring):
            seq = _sequence([_track('t', [_note(0, duration, 60)])], length_ticks=2112)
            return midi_synth.render_arrangement(arr, seq, [_pluck_patch('p', ring_s=ring)])[:, 0]

        held = render(1920, 0.4)  # Held for two seconds, beyond the natural ring time.
        self.assertGreater(float(np.max(np.abs(held[rate // 2:rate]))), 0.0)
        self.assertTrue(np.all(held[int(2.05 * rate):] == 0.0))

        short = render(48, 2.0)  # Note off at 0.05 s, release ends at 0.1 s.
        reference = render(1920, 2.0)
        start, end = int(.05 * rate), int(.1 * rate)
        gains = np.array([mc.fall((i / rate - .05) / .05) for i in range(start, end)])
        np.testing.assert_allclose(short[start:end], reference[start:end] * gains, atol=1e-12)
        self.assertGreater(float(np.max(np.abs(short[start:end]))), 0.0)
        self.assertTrue(np.all(short[end:] == 0.0))

    def test_all_five_engines_combine_deterministically(self):
        patches = [
            _additive_patch('p_add'),
            _fm_patch('p_fm'),
            _subtractive_patch('p_sub'),
            _pluck_patch('p_pluck'),
            _drum_patch('p_drums'),
        ]
        seq = _sequence([
            _track('t_add', [_note(0, 240, 60)]),
            _track('t_fm', [_note(120, 240, 64)]),
            _track('t_sub', [_note(240, 240, 67)]),
            _track('t_pluck', [_note(360, 240, 72)]),
            _track('t_drums', [_note(0, 60, 36, channel=9), _note(240, 60, 38, channel=9), _note(480, 60, 42, channel=9)]),
        ], length_ticks=960)
        arr = _arrangement([
            _part('t_add', 'add.json', pan=-0.5),
            _part('t_fm', 'fm.json', pan=0.5),
            _part('t_sub', 'sub.json', pan=-0.25),
            _part('t_pluck', 'pluck.json', pan=0.25),
            _part('t_drums', 'drums.json', channel=9, pan=0.0),
        ], sample_rate=16000, peak_dbfs=-1.0, seed=123)

        first = midi_synth.render_arrangement(arr, seq, patches)
        second = midi_synth.render_arrangement(arr, seq, patches)
        expected_info = mc.check_arrangement(arr, seq, patches)
        self.assertEqual(first.shape, (expected_info['samples'], 2))
        self.assertEqual(first.dtype, np.float64)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, second)
        self.assertGreater(float(np.max(np.abs(first))), 0.0)

    def test_fundamental_pitch_fft_peaks_c2_to_c6_within_1hz(self):
        sample_rate = 16000
        patch = _additive_patch('tone', attack=0.01, decay=0.01, sustain=1.0, release=0.02)
        for pitch in (36, 48, 60, 72, 84):  # C2..C6
            with self.subTest(pitch=pitch):
                seq = _sequence([_track('t', [_note(0, 1920, pitch)])], length_ticks=1920, ppqn=480,
                                tempo_events=[{'tick': 0, 'bpm': 120}])  # 2.0 seconds
                arr = _arrangement([_part('t', 'tone.json', pan=0.0)],
                                   sample_rate=sample_rate, peak_dbfs=-1.0, ending=mc.RING_OUT)
                stereo = midi_synth.render_arrangement(arr, seq, [patch])
                left = stereo[:, 0]
                # Steady-state window excluding attack and release.
                segment = left[sample_rate // 4:sample_rate * 7 // 4]
                self.assertAlmostEqual(float(np.mean(segment)), 0.0, delta=1e-3)
                windowed = segment * np.hanning(len(segment))
                padded = max(len(windowed) * 4, sample_rate * 4)
                spectrum = np.abs(np.fft.rfft(windowed, n=padded))
                freqs = np.fft.rfftfreq(padded, 1.0 / sample_rate)
                peak_hz = float(freqs[int(np.argmax(spectrum))])
                expected_hz = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
                self.assertAlmostEqual(peak_hz, expected_hz, delta=1.0)

    def test_tempo_changes_use_clock_for_sample_accurate_scheduling(self):
        sample_rate = 8000
        # 60 bpm for 480 ticks = 1.0 s (8000 samples), then 120 bpm for 480 ticks = 0.5 s (4000 samples)
        tempo_events = [{'tick': 0, 'bpm': 60}, {'tick': 480, 'bpm': 120}]
        seq = _sequence([
            _track('t', [_note(720, 240, 69)]),  # starts at 1.0 + 0.25 = 1.25 s = sample 10000
        ], length_ticks=960, ppqn=480, tempo_events=tempo_events)
        clock = mc.Clock(seq)
        note_start = clock.sample(720, sample_rate)
        self.assertEqual(note_start, 10000)

        patch = _additive_patch('p', attack=0.001, decay=0.001, sustain=1.0, release=0.02)
        arr = _arrangement([_part('t', 'p.json', pan=-1.0)],
                           sample_rate=sample_rate, peak_dbfs=-1.0, ending=mc.RING_OUT)
        stereo = midi_synth.render_arrangement(arr, seq, [patch])
        # Silence strictly before scheduled note start; sound immediately after.
        self.assertTrue(np.all(stereo[:note_start] == 0.0))
        self.assertGreater(float(np.max(np.abs(stereo[note_start + 1:note_start + 50, 0]))), 0.0)
        self.assertTrue(np.all(stereo[:, 1] == 0.0))

    def test_channel_selection_excludes_other_channels(self):
        sample_rate = 8000
        seq = _sequence([
            _track('t', [_note(0, 240, 60, channel=0), _note(480, 240, 72, channel=2)]),
        ], length_ticks=960, ppqn=480)
        patch = _additive_patch('p', release=0.02)
        arr = _arrangement([_part('t', 'p.json', channel=2, pan=0.0)],
                           sample_rate=sample_rate, peak_dbfs=-1.0, ending=mc.RING_OUT)
        info = mc.check_arrangement(arr, seq, [patch])
        self.assertEqual(info['notes_played'], 1)
        self.assertEqual(info['notes_left_out'], 1)

        stereo = midi_synth.render_arrangement(arr, seq, [patch])
        start_ch2 = mc.Clock(seq).sample(480, sample_rate)
        self.assertTrue(np.all(stereo[:start_ch2] == 0.0))
        self.assertGreater(float(np.max(np.abs(stereo[start_ch2:, :]))), 0.0)

    def test_part_gain_and_equal_power_pan(self):
        sample_rate = 8000
        seq = _sequence([
            _track('left', [_note(0, 480, 69)]),
            _track('right', [_note(0, 480, 69)]),
            _track('center', [_note(0, 480, 69)]),
        ], length_ticks=480)
        patch = _additive_patch('p', attack=0.001, decay=0.001, sustain=1.0, release=0.01)

        arr_l = _arrangement([_part('left', 'p.json', gain_db=0.0, pan=-1.0)],
                             sample_rate=sample_rate, sample_format='float32', peak_dbfs=None)
        arr_r = _arrangement([_part('right', 'p.json', gain_db=-6.0, pan=1.0)],
                             sample_rate=sample_rate, sample_format='float32', peak_dbfs=None)
        arr_c = _arrangement([_part('center', 'p.json', gain_db=0.0, pan=0.0)],
                             sample_rate=sample_rate, sample_format='float32', peak_dbfs=None)

        mix_l = midi_synth.render_arrangement(arr_l, seq, [patch])
        mix_r = midi_synth.render_arrangement(arr_r, seq, [patch])
        mix_c = midi_synth.render_arrangement(arr_c, seq, [patch])

        self.assertTrue(np.all(mix_l[:, 1] == 0.0))
        self.assertTrue(np.all(mix_r[:, 0] == 0.0))
        np.testing.assert_allclose(mix_r[:, 1], mix_l[:, 0] * (10.0 ** (-6.0 / 20.0)), rtol=0, atol=1e-12)
        np.testing.assert_allclose(mix_c[:, 0], mix_c[:, 1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(mix_c[:, 0] ** 2 + mix_c[:, 1] ** 2, mix_l[:, 0] ** 2, rtol=0, atol=1e-12)

    def test_steal_selection_release_and_ties(self):
        patch = _additive_patch('p', max_voices=2, release=0.5)
        part = _part('t', 'p.json')
        cases = [
            # Released note wins over an older held note.
            ([_note(0, 1440, 71), _note(240, 240, 60), _note(720, 120, 67)], 60),
            # Earliest release wins, even when it started later.
            ([_note(0, 480, 71), _note(120, 240, 60), _note(600, 120, 67)], 60),
            # Equal releases use earliest start before pitch.
            ([_note(0, 480, 71), _note(120, 360, 60), _note(600, 120, 67)], 71),
            # Equal starts use pitch before channel.
            ([_note(0, 960, 71, channel=0), _note(0, 960, 60, channel=1),
              _note(240, 120, 67)], 60),
            # Equal starts and pitches use lowest channel.
            ([_note(0, 960, 60, channel=0), _note(0, 960, 60, channel=1),
              _note(240, 120, 67)], 60),
        ]
        for notes, expected in cases:
            with self.subTest(notes=notes):
                seq = _sequence([_track('t', notes)], length_ticks=1440)
                voices = midi_synth._schedule_part(part, patch, notes, mc.Clock(seq), 8000, 42)
                victims = [v for v in voices if v.steal_sample is not None]
                self.assertEqual(len(victims), 1)
                self.assertEqual(victims[0].pitch, expected)
                if notes[0]['pitch'] == notes[1]['pitch']:
                    self.assertEqual(victims[0].channel, 0)

    def test_steal_fade_uses_contract_fall(self):
        fade = 40
        samples = midi_synth._apply_steal_fade(np.ones(50), 90, 100, fade)
        self.assertEqual(samples[9], 1.0)
        self.assertAlmostEqual(samples[10 + fade // 2], mc.fall(0.5), places=12)
        self.assertEqual(samples[-1], mc.fall(39 / fade))
        self.assertEqual(midi_synth._apply_steal_fade(np.ones(1), 140, 100, fade)[0], 0.0)

    def test_noise_seed_survives_unrelated_notes_and_parts(self):
        patch = _drum_patch('p')
        notes = [_note(240, 60, 38, channel=9), _note(480, 60, 42, channel=9)]
        part = _part('t', 'p.json', channel=9, pan=-1.0)
        arr = _arrangement([part], sample_format='float32', peak_dbfs=None)
        seq = _sequence([_track('t', notes)], length_ticks=960)
        baseline = midi_synth.render_arrangement(arr, seq, [patch])
        more_seq = _sequence([_track('t', [_note(0, 60, 36, channel=9)] + notes),
                              _track('other', [])], length_ticks=960)
        more_arr = _arrangement([_part('other', 'other.json'), part],
                                sample_format='float32', peak_dbfs=None)
        actual = midi_synth.render_arrangement(more_arr, more_seq, [patch, patch])
        start = mc.Clock(seq).sample(240, arr['sample_rate'])
        np.testing.assert_array_equal(actual[start:], baseline[start:])
        self.assertGreater(np.max(np.abs(baseline[start:])), 0)

    def test_polyphony_limit_steals_oldest_voice_with_fade(self):
        sample_rate = 8000
        fade_samples = mc.sample_count(mc.STOLEN_VOICE_FADE_S, sample_rate)
        self.assertEqual(fade_samples, 40)
        # Voice 0 plays pitch 60 for 1.0 s (960 ticks at 120 bpm).
        # Voice 1 starts at 0.25 s (240 ticks) with pitch 64; max_voices=1 must steal voice 0.
        seq = _sequence([
            _track('t', [
                _note(0, 960, 60),
                _note(240, 480, 64),
            ]),
        ], length_ticks=960, ppqn=480, tempo_events=[{'tick': 0, 'bpm': 120}])
        patch = _additive_patch('p', max_voices=1, attack=0.001, decay=0.001, sustain=1.0, release=0.05)

        arr = _arrangement([_part('t', 'p.json', pan=0.0)],
                           sample_rate=sample_rate, sample_format='float32', peak_dbfs=None, ending=mc.RING_OUT)
        stereo = midi_synth.render_arrangement(arr, seq, [patch])

        # Compare against rendering only note 1 alone (started at tick 240).
        seq_only_second = _sequence([_track('t', [_note(240, 480, 64)])], length_ticks=960, ppqn=480,
                                    tempo_events=[{'tick': 0, 'bpm': 120}])
        stereo_second = midi_synth.render_arrangement(arr, seq_only_second, [patch])

        steal_at = mc.Clock(seq).sample(240, sample_rate)
        # ring_out still keeps voice 0's scheduled full release length even after stealing.
        self.assertGreater(len(stereo), len(stereo_second))
        # After the stolen-voice fade window, only voice 1 remains (exact match).
        common_end = len(stereo_second)
        np.testing.assert_allclose(stereo[steal_at + fade_samples:common_end],
                                   stereo_second[steal_at + fade_samples:common_end],
                                   rtol=0, atol=1e-12)
        self.assertTrue(np.all(stereo[common_end:] == 0.0))
        # During the fade window, voice 0 contributes decaying energy.
        diff = np.abs(stereo[steal_at:steal_at + fade_samples, 0] - stereo_second[steal_at:steal_at + fade_samples, 0])
        self.assertGreater(float(np.max(diff)), 0.0)
        self.assertLess(float(diff[-1]), float(np.max(diff)))

    def test_loop_wraps_tail_and_ring_out_keeps_full_release(self):
        sample_rate = 8000
        # 480 ticks at 120 bpm = 0.5 s = 4000 samples. Note runs to end with 0.1 s release (800 samples).
        seq = _sequence([_track('t', [_note(0, 480, 69)])], length_ticks=480, ppqn=480,
                        tempo_events=[{'tick': 0, 'bpm': 120}])
        patch = _additive_patch('p', attack=0.05, decay=0.01, sustain=1.0, release=0.1)

        arr_ring = _arrangement([_part('t', 'p.json', pan=-1.0)], sample_rate=sample_rate,
                                sample_format='float32', peak_dbfs=None, ending=mc.RING_OUT)
        arr_loop = _arrangement([_part('t', 'p.json', pan=-1.0)], sample_rate=sample_rate,
                                sample_format='float32', peak_dbfs=None, ending=mc.LOOP)

        ring = midi_synth.render_arrangement(arr_ring, seq, [patch])
        loop = midi_synth.render_arrangement(arr_loop, seq, [patch])
        self.assertEqual(len(ring), 4800)
        self.assertEqual(len(loop), 4000)
        # Wrapped tail appears at the start of loop (where the dry attack alone started at 0).
        self.assertAlmostEqual(float(ring[0, 0]), 0.0, delta=1e-12)
        self.assertGreater(float(np.max(np.abs(loop[:200, 0]))), 0.0)
        np.testing.assert_allclose(loop[:800, 0], ring[:800, 0] + ring[4000:4800, 0], rtol=0, atol=1e-12)

    def test_peak_normalization_across_both_channels_and_silence(self):
        sample_rate = 8000
        seq = _sequence([_track('t', [_note(0, 240, 69)])], length_ticks=240)
        patch = _additive_patch('p', attack=0.001, decay=0.001, sustain=1.0, release=0.01)
        arr = _arrangement([_part('t', 'p.json', pan=-1.0, gain_db=-12.0)],
                           sample_rate=sample_rate, peak_dbfs=-6.0, ending=mc.RING_OUT)
        stereo = midi_synth.render_arrangement(arr, seq, [patch])
        expected_peak = 10.0 ** (-6.0 / 20.0)
        self.assertAlmostEqual(float(np.max(np.abs(stereo))), expected_peak, places=12)
        self.assertTrue(np.all(stereo[:, 1] == 0.0))

        # All-silent input with gain_db=-120 or drum? Better: empty track.
        empty_seq = _sequence([_track('t', [])], length_ticks=240)
        empty_arr = _arrangement([_part('t', 'p.json', channel=None)],
                                 sample_rate=sample_rate, peak_dbfs=-3.0, ending=mc.RING_OUT)
        silent = midi_synth.render_arrangement(empty_arr, empty_seq, [patch])
        self.assertTrue(np.all(silent == 0.0))
        self.assertTrue(np.isfinite(silent).all())

    def test_bounds_memory_and_work_before_mixing(self):
        sample_rate = 8000
        seq = _sequence([_track('t', [_note(0, 240, 69)])], length_ticks=240)
        patch = _additive_patch('p', release=0.02)
        arr = _arrangement([_part('t', 'p.json')], sample_rate=sample_rate, peak_dbfs=-1.0)

        with self.assertRaises(ValueError):
            midi_synth.render_arrangement(arr, seq, [patch], max_mix_bytes=1024)
        with self.assertRaises(ValueError):
            midi_synth.render_arrangement(arr, seq, [patch], max_work_samples=100)

    def test_write_wav_reopen_verifies_channels_length_silence_peaks_and_determinism(self):
        sample_rate = 16000
        # Left isolated tone at start, right isolated tone later, silence in between.
        seq = _sequence([
            _track('left', [_note(0, 240, 60)]),
            _track('right', [_note(960, 240, 72)]),
        ], length_ticks=1440, ppqn=480, tempo_events=[{'tick': 0, 'bpm': 120}])
        patch = _additive_patch('p', attack=0.005, decay=0.005, sustain=1.0, release=0.02)
        arr = _arrangement([
            _part('left', 'p.json', pan=-1.0),
            _part('right', 'p.json', pan=1.0),
        ], sample_rate=sample_rate, sample_format='int16', peak_dbfs=-3.0, ending=mc.RING_OUT, seed=7)

        expected_samples = mc.check_arrangement(arr, seq, [patch, patch])['samples']
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / 'a.wav'
            p2 = Path(tmp) / 'b.wav'
            meta1 = midi_synth.write_wav(p1, arr, seq, [patch, patch])
            meta2 = midi_synth.write_wav(p2, arr, seq, [patch, patch])

            b1 = p1.read_bytes()
            b2 = p2.read_bytes()
            self.assertEqual(hashlib.sha256(b1).hexdigest(), hashlib.sha256(b2).hexdigest())
            self.assertEqual(b1, b2)
            self.assertEqual(meta1['samples'], expected_samples)
            self.assertEqual(meta2['bytes'], len(b2))

            params, pcm = _read_pcm16_wav(p1)
            self.assertEqual(params['channels'], 2)
            self.assertEqual(params['sample_width'], 2)
            self.assertEqual(params['sample_rate'], sample_rate)
            self.assertEqual(params['frames'], expected_samples)

            clock = mc.Clock(seq)
            left_end = clock.sample(240, sample_rate) + mc.sample_count(0.02, sample_rate)
            right_start = clock.sample(960, sample_rate)
            # First region has left only; middle gap is exact silence; last region has right only.
            self.assertGreater(int(np.max(np.abs(pcm[:left_end, 0]))), 0)
            self.assertTrue(np.all(pcm[:left_end, 1] == 0))
            self.assertTrue(np.all(pcm[left_end:right_start] == 0))
            self.assertTrue(np.all(pcm[right_start:, 0] == 0))
            self.assertGreater(int(np.max(np.abs(pcm[right_start:, 1]))), 0)

            expected_pcm_peak = round(32767.0 * 10.0 ** (-3.0 / 20.0))
            self.assertAlmostEqual(int(np.max(np.abs(pcm))), expected_pcm_peak, delta=1)

    def test_rejects_unsupported_output_formats(self):
        seq = _sequence([_track('t', [_note(0, 240, 69)])], length_ticks=240)
        patch = _additive_patch('p')
        arr_f32 = _arrangement([_part('t', 'p.json')], sample_rate=8000, sample_format='float32', peak_dbfs=-1.0)
        with self.assertRaises(ValueError):
            midi_synth.render_wav_bytes(arr_f32, seq, [patch])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                midi_synth.write_wav(Path(tmp) / 'out.wav', arr_f32, seq, [patch])

        arr_unknown = dict(arr_f32, sample_format='int24')
        with self.assertRaises(ValueError):
            midi_synth.encode_wav_bytes(np.zeros((10, 2), dtype=np.float64), 8000, sample_format='int24')
        with self.assertRaises(ValueError):
            midi_synth.render_wav_bytes(arr_unknown, seq, [patch])

        arr_mono = dict(arr_f32, sample_format='int16', output_mode='mono')
        with self.assertRaises(ValueError):
            midi_synth.render_arrangement(arr_mono, seq, [patch])


if __name__ == '__main__':
    unittest.main()
