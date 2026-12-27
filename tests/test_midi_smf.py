"""Handcrafted Standard MIDI File reader fixtures."""
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import midi_smf
from midi_contracts import validate_contract


def smf(*tracks, fmt=1, division=480):
    return (b'MThd' + struct.pack('>IHHH', 6, fmt, len(tracks), division) +
            b''.join(b'MTrk' + struct.pack('>I', len(track)) + track for track in tracks))


END = b'\x00\xff\x2f\x00'


class ReaderTests(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).resolve() / 'song.mid'
            path.write_bytes(data)
            return midi_smf.read_smf(path)

    def test_capability_table_lists_reader_and_validator(self):
        catalog = Path(__file__).resolve().parents[1] / 'docs/capabilities.md'
        rows = [line for line in catalog.read_text(encoding='utf-8').splitlines()
                if line.startswith('|') and '../references/midi-contracts.md' in line]
        self.assertTrue(any('midi_seq.py validate --file FILE' in row for row in rows))
        self.assertTrue(any('| Works |' in row and 'midi_smf.read_smf(path)' in row
                            for row in rows), rows)
        self.assertNotIn('no midi import', ' '.join(rows).lower())

    def test_channels_running_tempo_and_silence(self):
        conductor = (b'\x00\xff\x51\x03\x07\xa1\x20' +
                     b'\x83\x60\xff\x51\x03\x0f\x42\x40' + END)
        notes = (b'\x00\xc0\x05\x00\xb1\x07\x64\x00\x90\x3c\x64'
                 b'\x00\x91\x3c\x50\x81\x70\x3c\x00'
                 b'\x00\x80\x3c\x40\x83\x60\xff\x2f\x00')
        seq, report = self.read(smf(conductor, notes))
        validate_contract(seq)
        self.assertEqual(seq['length_ticks'], 720)
        self.assertEqual(seq['tempo_events'], [dict(tick=0, bpm=120), dict(tick=480, bpm=60)])
        self.assertEqual([(n['channel'], n['duration_ticks']) for n in seq['tracks'][0]['notes']], [(0, 240), (1, 240)])
        self.assertEqual(seq['tracks'][0]['programs'][0]['program'], 5)
        self.assertEqual(seq['tracks'][0]['controls'][0]['channel'], 1)

    def test_ppqn_rescaling_notice(self):
        def quarter_note(division):
            return b'\x00\x90\x3c\x64' + bytes([division]) + b'\x80\x3c\x00' + END

        native, notices = self.read(smf(quarter_note(48), fmt=0, division=48))
        self.assertEqual(notices, [])
        self.assertEqual(native['ppqn'], 48)
        self.assertEqual(native['tracks'][0]['notes'][0]['duration_ticks'], 48)
        scaled, notices = self.read(smf(quarter_note(24), fmt=0, division=24))
        self.assertEqual(scaled, native)
        self.assertEqual(notices, [dict(kind='ppqn-rescaled', source_ppqn=24, result_ppqn=48)])

    def test_ppqn_rescaling_once_per_file(self):
        track = b'\x00\x90\x3c\x64\x11\x80\x3c\x00' + END
        seq, notices = self.read(smf(END, track, track, division=17))
        self.assertEqual(seq['ppqn'], 51)
        self.assertEqual([t['notes'][0]['duration_ticks'] for t in seq['tracks']], [51, 51])
        self.assertEqual(notices, [dict(kind='ppqn-rescaled', source_ppqn=17, result_ppqn=51)])

    def test_dangling_and_defaults(self):
        seq, report = self.read(smf(b'\x00\x90\x3c\x64\x60\xff\x2f\x00', fmt=0, division=24))
        validate_contract(seq)
        self.assertEqual(seq['ppqn'], 48)
        self.assertEqual(seq['tracks'][0]['notes'][0]['duration_ticks'], 192)
        self.assertEqual(seq['time_signatures'][0]['numerator'], 4)
        self.assertEqual(report, [dict(kind='ppqn-rescaled', source_ppqn=24, result_ppqn=48),
                                  dict(kind='dangling-note', tick=0, track='track-1')])

    def test_invalid_and_path_free(self):
        fixtures = [smf(END, fmt=2), smf(END, fmt=0, division=961),
                    smf(b'\x81\x80\x80\x80\x00' + END, fmt=0),
                    smf(b'\x00\x90\x3c', fmt=0), smf(END, fmt=0)[:-1],
                    smf(b'\x00\x90\x3c\x64' + END, fmt=0)]
        for data in fixtures[:-1]:
            with self.subTest(data=data), self.assertRaises(ValueError) as caught:
                self.read(data)
            self.assertNotIn('song.mid', str(caught.exception))
        with mock.patch.object(midi_smf, 'MAX_EVENTS', 2), self.assertRaises(ValueError):
            self.read(smf(b'\x00\xc0\x01' * 3 + END, fmt=0))

    def test_closes_descriptors_on_rejection(self):
        opened = []
        native_open = os.open

        def record_open(*args, **kwargs):
            opened.append(native_open(*args, **kwargs))
            return opened[-1]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path = root / 'song.mid'
            path.write_bytes(smf(b'\x01' + END[1:], fmt=0))
            with mock.patch('os.open', record_open):
                # Windows may reject the directory in os.open itself.
                with self.assertRaises(ValueError):
                    midi_smf.read_smf(root)
                with mock.patch('os.fdopen', side_effect=OSError) as wrap:
                    with self.assertRaisesRegex(ValueError, 'Cannot read MIDI input'):
                        midi_smf.read_smf(path)
                    wrap.assert_called_once()
            self.assertTrue(opened)
            for fd in set(opened):
                with self.subTest(fd=fd), self.assertRaises(OSError):
                    os.fstat(fd)

    def test_fixtures_under_symlinked_temp_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            link = root / 'alias'
            target = root / 'temp'
            target.mkdir()
            try:
                link.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest('symlinks unavailable')
            with mock.patch.object(tempfile, 'tempdir', str(link)):
                seq, _ = self.read(smf(b'\x01' + END[1:], fmt=0))
                self.assertEqual(seq['length_ticks'], 1)
                with self.assertRaisesRegex(ValueError, 'Unsupported MIDI division'):
                    self.read(smf(END, fmt=0, division=961))

    def test_symlink(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path = root / 'song.mid'
            path.write_bytes(smf(b'\x01' + END[1:], fmt=0))
            link = root / 'link.mid'
            try:
                os.symlink(path, link)
            except (OSError, NotImplementedError):
                self.skipTest('symlinks unavailable')
            with self.assertRaisesRegex(ValueError, 'Symlink inputs') as caught:
                midi_smf.read_smf(link)
            self.assertNotIn(str(path), str(caught.exception))

class EdgeTests(unittest.TestCase):
    read = ReaderTests.read

    def test_header_extensions(self):
        music = b'\x00\xc0\x05\x01\xff\x2f\x00'
        for data in (smf(music, fmt=0), smf(END, music)):
            header = b'MThd' + struct.pack('>I', 8) + data[8:14]
            with self.subTest(data=data):
                self.assertEqual(self.read(header + b'\xff\x00' + data[14:]), self.read(data))
                with self.assertRaisesRegex(ValueError, 'Truncated'):
                    self.read(header + b'\xff')
                with self.assertRaisesRegex(ValueError, 'Invalid MIDI header'):
                    self.read(b'MThd' + struct.pack('>I', 5) + data[8:])

    def test_map_payload_lengths(self):
        end = b'\x01\xff\x2f\x00'
        for meta, fields, name, expected in (
                (0x51, b'\x0f\x42\x40', 'tempo_events', dict(tick=0, bpm=60)),
                (0x58, b'\x03\x03\x18\x08', 'time_signatures', dict(tick=0, numerator=3, denominator=8)),
                (0x59, b'\xff\x01', 'keys', dict(tick=0, tonic='D', scale='minor'))):
            prefix = bytes([0, 0xff, meta])
            with self.subTest(meta=meta, case='extended'):
                event = prefix + bytes([len(fields) + 1]) + fields + b'\xff'
                seq, _ = self.read(smf(event + end, fmt=0))
                self.assertEqual(seq[name], [expected])
                self.assertEqual(seq['length_ticks'], 1)
            with self.subTest(meta=meta, case='short'), self.assertRaises(ValueError):
                self.read(smf(prefix + bytes([len(fields) - 1]) + fields[:-1] + end, fmt=0))

    def test_omitted_meta_fields(self):
        end = b'\x01\xff\x2f\x00'
        seq, notices = self.read(smf(b'\x00\xff\x00\x00' + end, fmt=0))
        self.assertEqual(seq['length_ticks'], 1)
        self.assertEqual(notices, [dict(kind='meta-event-omitted', track=0, tick=0)])
        for meta, fields in (
                (0x00, b'\x00\x01'), (0x20, b'\x00'), (0x20, b'\x0f'),
                (0x21, b'\x01'), (0x54, b'\x77\x3b\x3b\x1d\x63'),
                (0x70, b''), (0x7f, b'\x7d'), (0x7f, b'\x00\x01\x02')):
            for payload in (fields, fields + b'\xff'):
                event = bytes([0, 0xff, meta, len(payload)]) + payload
                with self.subTest(meta=meta, payload=payload):
                    seq, notices = self.read(smf(event + end, fmt=0))
                    self.assertEqual(seq['length_ticks'], 1)
                    self.assertEqual(notices, [dict(kind='meta-event-omitted', track=0, tick=0)])

    def test_malformed_omitted_meta_fields(self):
        end = b'\x01\xff\x2f\x00'
        for meta, payloads in (
                (0x00, [b'\x01']),
                (0x20, [b'', b'\x10', b'\xff\x00']),
                (0x21, [b'']),
                (0x54, [bytes(n) for n in range(5)]),
                (0x7f, [b'', b'\x00', b'\x00\x01', b'\x80', b'\x00\x80\x01', b'\x00\x01\xff'])):
            for payload in payloads:
                event = bytes([0, 0xff, meta, len(payload)]) + payload
                with self.subTest(meta=meta, payload=payload), self.assertRaises(ValueError):
                    self.read(smf(event + end, fmt=0))

    def test_initial_meta_placement(self):
        end = b'\x01\xff\x2f\x00'
        for event in (b'\xff\x00\x02\x00\x01', b'\xff\x00\x00', b'\xff\x54\x05' + bytes(5)):
            with self.subTest(event=event, delta=1), self.assertRaises(ValueError):
                self.read(smf(b'\x01' + event + END, fmt=0))
            for prior in (b'\x00\xc0\x05', b'\x00\xd0\x01', b'\x00\xf0\x02\x7d\xf7', b'\x00\xf7\x01\xf8'):
                # An intervening meta event clears running status but cannot undo transmission.
                track = prior + b'\x00\xff\x01\x00\x00' + event + end
                with self.subTest(event=event, prior=prior), self.assertRaises(ValueError):
                    self.read(smf(track, fmt=0))
            _, notices = self.read(smf(b'\x00\xff\x03\x01A\x00' + event + end, fmt=0))
            self.assertEqual(notices, [dict(kind='meta-event-omitted', track=0, tick=0)])

    def test_type_one_smpte_offset_track(self):
        offset = b'\x00\xff\x54\x05' + bytes(5)
        end = b'\x01\xff\x2f\x00'
        with self.assertRaises(ValueError):
            self.read(smf(END, offset + end))
        _, notices = self.read(smf(offset + END, end))
        self.assertEqual(notices, [dict(kind='meta-event-omitted', track=0, tick=0)])

    def test_smpte_drop_frame_labels(self):
        def file_with_offset(hour, minute, second, frame):
            event = b'\x00\xff\x54\x05' + bytes([hour, minute, second, frame, 0])
            return smf(event + b'\x01\xff\x2f\x00', fmt=0)

        for fields in ((0x40, 1, 0, 0), (0x57, 59, 0, 1)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.read(file_with_offset(*fields))
        for fields in ((0x40, 1, 0, 2), (0x40, 10, 0, 0), (0x40, 1, 1, 1), (0x60, 1, 0, 0)):
            with self.subTest(fields=fields):
                _, notices = self.read(file_with_offset(*fields))
                self.assertEqual(notices, [dict(kind='meta-event-omitted', track=0, tick=0)])

    def test_smpte_offset_ranges(self):
        for fields in ((128, 0, 0, 0, 0), (24, 0, 0, 0, 0), (0, 60, 0, 0, 0),
                       (0, 0, 60, 0, 0), (0, 0, 0, 0, 100),
                       (0, 0, 0, 24, 0), (32, 0, 0, 25, 0),
                       (64, 0, 0, 30, 0), (96, 0, 0, 30, 0)):
            event = b'\x00\xff\x54\x05' + bytes(fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.read(smf(event + b'\x01\xff\x2f\x00', fmt=0))

    def test_end_event_extension_must_finish_track(self):
        end = b'\x01\xff\x2f\x01\xff'
        seq, _ = self.read(smf(end, fmt=0))
        self.assertEqual(seq['length_ticks'], 1)
        with self.assertRaises(ValueError):
            self.read(smf(end + END, fmt=0))

    def test_sysex_packet_data_and_escape(self):
        end = b'\x01\xff\x2f\x00'
        for status in (0x80, 0xc0, 0xf0, 0xf2, 0xf7):
            packet = bytes([4, 0x7d, status, 5, 0xf7])
            for start in (b'\x00\xf0', b'\x00\xf0\x01\x7d\x00\xf7'):
                with self.subTest(start=start, status=status), self.assertRaises(ValueError):
                    self.read(smf(start + packet + end, fmt=0))
            _, notices = self.read(smf(b'\x00\xf7' + packet + end, fmt=0))
            self.assertEqual([n['kind'] for n in notices], ['system-event-omitted'])

    def test_sysex_id_across_packets(self):
        def track(*packets):
            events = b''.join(bytes([0, 0xf7 if i else 0xf0, len(data)]) + data
                              for i, data in enumerate(packets))
            return events + b'\x01\xff\x2f\x00'

        for packets in ((b'\x00\x01\x02\xf7',),
                        (b'\xf8', b'\x7d\xf7'),
                        (b'\x00', b'\x01\x02\xf7'),
                        (b'\x00\x01', b'\x02\xf7'),
                        (b'', b'\xf8\x00', b'\x01\xfe', b'\x02', b'\xf7')):
            with self.subTest(packets=packets):
                _, notices = self.read(smf(track(*packets), fmt=0))
                self.assertEqual(notices, [dict(kind='system-event-omitted', track=0, tick=0)] * len(packets))

        for packets in ((b'\xf7',), (b'\x00\xf7',), (b'\x00\x01\xf7',),
                        (b'\xf8', b'\xf7'),
                        (b'\x00', b'\x01\xf7'),
                        (b'\x00\x01', b'\xf7'),
                        (b'\xf8\x00', b'\xfe', b'\x01\xf8\xf7')):
            with self.subTest(packets=packets), self.assertRaisesRegex(ValueError, 'Incomplete MIDI ID'):
                self.read(smf(track(*packets), fmt=0))

    def test_sysex_id_resets_after_terminator(self):
        complete = b'\x00\xf0\x02\x7d\xf7'
        end = b'\x01\xff\x2f\x00'
        with self.assertRaisesRegex(ValueError, 'Incomplete MIDI ID'):
            self.read(smf(complete + b'\x00\xf0\x01\xf7' + end, fmt=0))
        # The same payload in a standalone escape needs no ID.
        _, notices = self.read(smf(complete + b'\x00\xf7\x01\xf7' + end, fmt=0))
        self.assertEqual(notices, [dict(kind='system-event-omitted', track=0, tick=0)] * 2)

    def test_sysex_completion_and_escape(self):
        end = b'\x01\xff\x2f\x00'
        for events in (b'\x00\xf0\x03\x7d\xf8\xf7',
                       b'\x00\xf0\x03\x7d\x01\xf7',
                       b'\x00\xf0\x02\x7d\x01\x00\xf7\x01\xf7',
                       b'\x00\xf0\x01\x7d\x00\xf7\x01\x01\x00\xf7\x01\xf7',
                       b'\x00\xf7\x02\x7d\x01'):
            with self.subTest(events=events):
                seq, _ = self.read(smf(events + end, fmt=0))
                validate_contract(seq)
        for events in (b'\x00\xf0\x02\x7d\x01',
                       b'\x00\xf0\x01\x7d\x00\xf7\x01\x01',
                       b'\x00\xf0\x01\x7d\x00\xc0\x05\x00\xf7\x01\xf7',
                       b'\x00\xf0\x01\x7d\x00\xf0\x02\x7d\xf7'):
            with self.subTest(events=events), self.assertRaises(ValueError):
                self.read(smf(events + end, fmt=0))

    def test_unknown_chunks_preserve_track_order(self):
        extra = b'JUNK' + struct.pack('>I', 4) + b'MTrk'
        music = b'\x00\xc0\x05\x01\xff\x2f\x00'
        for data in (smf(music, fmt=0), smf(END, music)):
            with self.subTest(data=data):
                expected, _ = self.read(data)
                chunks = data[14:].replace(b'MTrk', extra + b'MTrk')
                seq, notices = self.read(data[:14] + chunks + extra)
                self.assertEqual(seq, expected)
                self.assertEqual(notices, [dict(kind='unknown-chunks-omitted',
                                                count=data.count(b'MTrk') + 1)])

    def test_chunk_bounds_and_track_count(self):
        data = smf(b'\x01\xff\x2f\x00', fmt=0)
        for invalid in (data + b'JUNK', data + b'JUNK\x00\x00\x00\x02x',
                        data + data[14:], data + data[:14],
                        smf(b'\x01\xff\x2f\x00', END)[:-12] + b'JUNK\x00\x00\x00\x00'):
            with self.subTest(data=invalid), self.assertRaises(ValueError):
                self.read(invalid)

    def test_late_sequence_and_track_names_are_rejected(self):
        late = b'\x01\xff\x03\x01A' + END
        # A zero delta still places the replacement at the previous event's tick.
        replacement = b'\x00\xff\x03\x01B\x01\xc0\x05\x00\xff\x03\x01A' + END
        for data in (smf(late, fmt=0), smf(late, END), smf(END, replacement)):
            with self.subTest(data=data):
                with self.assertRaises(ValueError) as caught:
                    self.read(data)
                self.assertEqual(str(caught.exception), 'Sequence or track name must be at tick zero.')

    def test_replaced_names_at_tick_zero_report_omissions_without_text(self):
        names = (b'\x00\xff\x03\x05Alpha\x00\xff\x03\x04Beta'
                 b'\x00\xff\x03\x05Gamma\x00\xff\x03\x05Delta')
        seq, notices = self.read(smf(names + b'\x03\xff\x2f\x00', fmt=0))
        self.assertEqual(seq['length_ticks'], 3)
        self.assertEqual(seq['tracks'][0]['name'], 'Delta')
        self.assertEqual(notices, [dict(kind='track-name-omitted', track=0, tick=0)] * 3)

    def test_discarded_conductor_name_notice(self):
        conductor = b'\x00\xff\x03\x06Secret\x00\xff\x51\x03\x07\xa1\x20\x01\xff\x2f\x00'
        music = b'\x00\xc0\x01\x01\xff\x2f\x00'
        seq, notices = self.read(smf(conductor, music))
        self.assertEqual(len(seq['tracks']), 1)
        self.assertEqual([n for n in notices if n['kind'] == 'track-name-omitted'],
                         [dict(kind='track-name-omitted', track=0)])
        self.assertNotIn('Secret', str(notices))
        seq, notices = self.read(smf(conductor))
        self.assertEqual(seq['tracks'][0]['name'], 'Secret')
        self.assertFalse(any(n['kind'] == 'track-name-omitted' for n in notices))
        seq, notices = self.read(smf(conductor[:-4] + b'\x00\xc0\x01' + conductor[-4:], music))
        self.assertEqual(seq['tracks'][0]['name'], 'Secret')
        self.assertFalse(any(n['kind'] == 'track-name-omitted' for n in notices))

    def test_parent_traversal_after_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / 'other' / 'sub').mkdir(parents=True)
            (root / 'song.mid').write_bytes(smf(b'\x01' + END[1:], fmt=0))
            (root / 'other' / 'song.mid').write_bytes(smf(b'\x02' + END[1:], fmt=0))
            try:
                (root / 'link').symlink_to(root / 'other' / 'sub', target_is_directory=True)
            except (OSError, NotImplementedError):
                self.skipTest('symlinks unavailable')
            with self.assertRaisesRegex(ValueError, 'Parent traversal') as caught:
                midi_smf.read_smf(root / 'link' / '..' / 'song.mid')
            self.assertNotIn(str(root), str(caught.exception))

    def test_meta_type_must_be_seven_bit(self):
        with self.assertRaises(ValueError) as caught:
            self.read(smf(b'\x00\xff\x80\x00\x01\xff\x2f\x00', fmt=0))
        self.assertNotIn('song.mid', str(caught.exception))
        _, notices = self.read(smf(b'\x00\xff\x7f\x01\x7d\x01\xff\x2f\x00', fmt=0))
        self.assertEqual([n['kind'] for n in notices], ['meta-event-omitted'])

    def test_track_name_decoding_notice(self):
        for payload, changed in [(b'A\xffB', True), (b'A\xef\xbf\xbdB', False),
                                 (b' A\xffB ', True)]:
            with self.subTest(payload=payload):
                seq, notices = self.read(smf(b'\x00\xff\x03' + bytes([len(payload)]) + payload +
                                             b'\x01\xff\x2f\x00', fmt=0))
                self.assertEqual(seq['tracks'][0]['name'], 'A\ufffdB')
                self.assertEqual(sum(n['kind'] == 'track-name-changed' for n in notices), int(changed))

    def test_dangling_note_outcomes_use_final_length(self):
        for extra, kept in [(b'', False), (b'\x01\xc0\x00', True),
                            (b'\x00\x90\x3d\x40\x00\x80\x3d\x00', True)]:
            with self.subTest(extra=extra):
                seq, notices = self.read(smf(b'\x60\x90\x3c\x40' + extra + END, fmt=0))
                self.assertEqual(any(n['pitch'] == 60 for n in seq['tracks'][0]['notes']), kept)
                kinds = [n['kind'] for n in notices]
                self.assertIn('dangling-note' if kept else 'dangling-note-omitted', kinds)
                self.assertNotIn('dangling-note-omitted' if kept else 'dangling-note', kinds)

    def test_track_limit_applies_after_conductor_removal(self):
        conductor = b'\x00\xff\x51\x03\x07\xa1\x20\x01\xff\x2f\x00'
        musical = b'\x00\xc0\x01\x01\xff\x2f\x00'
        seq, _ = self.read(smf(conductor, *([musical] * 64)))
        self.assertEqual(len(seq['tracks']), 64)
        validate_contract(seq)
        with self.assertRaises(ValueError):
            self.read(smf(musical, *([musical] * 64)))
        with self.assertRaises(ValueError):
            self.read(smf(conductor, *([musical] * 65)))

    def test_map_conflicts_and_simultaneous_hits(self):
        one = b'\x00\xff\x51\x03\x07\xa1\x20\x01\xff\x2f\x00'
        two = (b'\x00\xff\x51\x03\x0f\x42\x40\x00\x90\x3c\x40'
               b'\x00\x80\x3c\x00\x00\x90\x3c\x50\x00\x80\x3c\x00' + END)
        seq, notices = self.read(smf(one, two))
        validate_contract(seq)
        self.assertEqual(seq['tempo_events'][0]['bpm'], 60)
        self.assertEqual(seq['tracks'][0]['notes'][0]['velocity'], 80)
        self.assertEqual(len(seq['tracks'][0]['notes']), 1)
        self.assertTrue(any(x['kind'] == 'duplicate-tempo_events' for x in notices))
        self.assertEqual([n for n in notices if n['kind'] == 'note-duration-extended'],
                         [dict(kind='note-duration-extended', track=1, tick=0, channel=0, pitch=60)])

    def test_empty_track_and_file_limits(self):
        with self.assertRaises(ValueError):
            self.read(smf(END, fmt=0))
        with mock.patch.object(midi_smf, 'MAX_BYTES', 10), self.assertRaises(ValueError):
            self.read(smf(END, fmt=0))

    def test_same_tick_hit_before_silence(self):
        hit = b'\x00\x90\x3c\x40\x00\x80\x3c\x00\x60\xff\x2f\x00'
        one_tick = b'\x00\x90\x3c\x40\x01\x80\x3c\x00\x5f\xff\x2f\x00'
        seq, notices = self.read(smf(hit, fmt=0))
        native, unchanged = self.read(smf(one_tick, fmt=0))
        self.assertEqual(seq, native)
        self.assertEqual(seq['length_ticks'], 96)
        self.assertEqual(seq['tracks'][0]['notes'][0]['duration_ticks'], 1)
        self.assertEqual(unchanged, [])
        self.assertEqual(notices, [dict(kind='note-duration-extended', track=0, tick=0, channel=0, pitch=60)])

    def test_trailing_hit_extends_end(self):
        seq, notices = self.read(smf(b'\x00\x90\x3c\x40\x00\x80\x3c\x00' + END, fmt=0))
        validate_contract(seq)
        self.assertEqual(seq['length_ticks'], 1)
        self.assertCountEqual(notices, [dict(kind='note-duration-extended', track=0, tick=0, channel=0, pitch=60),
                                        dict(kind='length-extended', tick=1)])

    def test_trailing_hits_extend_end_once(self):
        hits = b'\x03\x99\x24\x40\x00\x24\x00\x00\x92\x3d\x40\x00\x82\x3d\x00'
        seq, notices = self.read(smf(END, hits + END, division=24))
        validate_contract(seq)
        self.assertEqual(seq['length_ticks'], 7)
        self.assertEqual([n['duration_ticks'] for n in seq['tracks'][0]['notes']], [1, 1])
        self.assertCountEqual(notices, [
            dict(kind='ppqn-rescaled', source_ppqn=24, result_ppqn=48),
            dict(kind='note-duration-extended', track=1, tick=6, channel=9, pitch=36),
            dict(kind='note-duration-extended', track=1, tick=6, channel=2, pitch=61),
            dict(kind='length-extended', tick=7),
        ])


if __name__ == '__main__':
    unittest.main()
