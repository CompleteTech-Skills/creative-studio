"""Real media and adversarial acceptance for the separate video-only export path.

All input images in this module are synthetic test fixtures, never production
art. The integration cases execute the installed FFmpeg and ffprobe binaries.
"""
from copy import deepcopy
from fractions import Fraction
import hashlib
import io
import errno
import fnmatch
import json
import os
from pathlib import Path
import shutil
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave
import zlib

from PIL import Image, ImageCms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video as video

# Only the type box is real. Tests using this prefix simulate all media tools.
SIMULATED_MP4_FTYP = b'\x00\x00\x00\x14ftypisom\x00\x00\x00\x00mp41'


def mp4_box(kind, payload=b'', *, extended=False, to_eof=False):
    if extended:
        return struct.pack('>I4sQ', 1, kind, 16 + len(payload)) + payload
    return struct.pack('>I4s', 0 if to_eof else 8 + len(payload), kind) + payload


def ebml_element(element, payload):
    for width in range(1, 9):
        marker = 1 << (7 * width)
        if len(payload) < marker - 1:
            return element + (marker | len(payload)).to_bytes(width, 'big') + payload
    raise ValueError('EBML test payload is too large')


class ObservedReads(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.reads = []

    def read(self, length=-1):
        self.reads.append((self.tell(), length))
        return super().read(length)


MEDIA_AVAILABLE = bool(shutil.which('ffmpeg') and shutil.which('ffprobe') and video.secure_publication_supported())
if os.environ.get('HATCH_SILENT_MEDIA_TEST') == '1' and not MEDIA_AVAILABLE:
    raise RuntimeError('HATCH_SILENT_MEDIA_TEST requires real FFmpeg and ffprobe')


class SilentMediaDiscovery(unittest.TestCase):
    def test_workflow_discovers_cinematics_delivery_cases(self):
        root = Path(__file__).resolve().parents[1]
        workflow = (root / '.github/workflows/silent-video.yml').read_text(encoding='utf-8')
        commands = [shlex.split(line.strip().split(' | ', 1)[0][len('- run: '):])
                    for line in workflow.splitlines()
                    if line.strip().startswith('- run: python -m unittest discover -s tests/optional ')]
        self.assertTrue(commands, 'silent media workflow must discover optional tests')
        filename = 'test_silent_video_cinematics3d_native.py'
        self.assertTrue(any(fnmatch.fnmatchcase(filename, command[command.index('-p') + 1])
                            for command in commands))
        suite = unittest.TestLoader().discover(str(root / 'tests/optional'), pattern=filename)
        ids = {case.id().rsplit('.', 1)[-1] for group in suite for cases in group for case in cases}
        self.assertEqual(ids, {'test_blender_inventory_exports_ordered_silent_mp4_and_webm',
                               'test_changed_frame_is_rejected_before_encode'})


def chunk(kind, payload):
    return (struct.pack('>I', len(payload)) + kind + payload +
            struct.pack('>I', zlib.crc32(kind + payload)))


class SilentContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='silent-contract-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paths = []
        for index in range(6):
            path = self.root / ('%06d.png' % index)
            # Each frame has a distinct moving patch so pixel verification can
            # detect reordered or frozen content, not merely frame cardinality.
            image = Image.new('RGB', (64, 48), (18 + index * 20, 36, 80))
            image.paste((230, 200, 20), (index * 6, 12, index * 6 + 12, 32))
            image.save(path)
            self.paths.append(path.name)
        self.source = video.build_source(self.root, self.paths,
                                         fps={'numerator': 24, 'denominator': 1},
                                         origin='synthetic')
        self.request = video.make_request(self.source)

    def test_container_identity_reads_bounded_structured_headers(self):
        artifact = self.root / 'container-type.bin'
        webm = b'\x1a\x45\xdf\xa3\x88\x42\x82\x85webm\x00'
        for container, header in (
                ('mp4', b'\x00\x00\x00\x08free' + SIMULATED_MP4_FTYP),
                ('webm', webm)):
            with self.subTest(container=container):
                artifact.write_bytes(header)
                video._check_container_header(artifact, container)
                artifact.write_bytes(header[:-1])
                with self.assertRaisesRegex(ValueError, 'encoded container mismatch'):
                    video._check_container_header(artifact, container)

    def test_webm_identity_skips_padded_ebml_elements_and_checks_extents(self):
        artifact = self.root / 'padded.webm'
        ebml = b'\x1a\x45\xdf\xa3'
        doc_type = ebml_element(b'\x42\x82', b'webm')
        void = ebml_element(b'\xec', b'\0' * (64 * 1024))
        padded = ebml_element(ebml, doc_type + void)
        for label, data, expected in (
                ('padding-after-type', padded, True),
                ('padding-before-type', ebml_element(ebml, void + doc_type), True),
                ('truncated-padding', padded[:-1], False),
                ('padding-crosses-parent', ebml_element(ebml, doc_type + void[:-1]) + b'\0', False),
                ('unknown-element-size', ebml_element(ebml, doc_type + b'\xec\xff'), False),
                ('duplicate-type-after-padding', ebml_element(ebml, doc_type + void + doc_type), False),
                ('type-outside-header', ebml_element(ebml, void) + doc_type, False),
                ('matroska', ebml_element(ebml, ebml_element(b'\x42\x82', b'matroska') + void), False),
                ('terminated-type', ebml_element(ebml, ebml_element(b'\x42\x82', b'webm\0x')), True)):
            with self.subTest(case=label):
                artifact.write_bytes(data)
                if expected:
                    video._check_container_header(artifact, 'webm')
                else:
                    with self.assertRaisesRegex(ValueError, 'encoded container mismatch'):
                        video._check_container_header(artifact, 'webm')
        stream = ObservedReads(padded)
        self.assertTrue(video._webm_file_matches(stream, len(padded)))
        self.assertEqual(sum(length for _, length in stream.reads), 18)

    def test_webm_identity_caps_ebml_element_count_and_bytes_read(self):
        ebml = b'\x1a\x45\xdf\xa3'
        doc_type = ebml_element(b'\x42\x82', b'webm')
        max_elements = 4096
        max_bytes = video.MAX_CONTAINER_HEADER_BYTES
        void = ebml_element(b'\xec', b'')
        # Four ID bytes and a three-byte size for the header, then two ID
        # bytes and a three-byte size for the DocType.
        exact_doc_type = ebml_element(b'\x42\x82', b'webm' + b'\0' * (max_bytes - 16))
        oversized_doc_type = ebml_element(b'\x42\x82', b'webm' + b'\0' * (max_bytes - 15))
        for label, children, expected in (
                ('element-limit', doc_type + void * (max_elements - 1), True),
                ('over-element-limit', doc_type + void * max_elements, False),
                ('byte-limit', exact_doc_type, True),
                ('over-byte-limit', oversized_doc_type, False)):
            with self.subTest(case=label):
                data = ebml_element(ebml, children)
                stream = ObservedReads(data)
                if expected:
                    self.assertTrue(video._webm_file_matches(stream, len(data)))
                else:
                    with self.assertRaisesRegex(ValueError, 'encoded container mismatch'):
                        video._webm_file_matches(stream, len(data))
                bytes_read = sum(length for _, length in stream.reads)
                self.assertLessEqual(bytes_read, max_bytes)
                if label == 'byte-limit':
                    self.assertEqual(bytes_read, max_bytes)

    def test_mp4_version_brand_requires_a_matching_major_type(self):
        cases = (
            (b'isom', (b'iso2', b'avc1', b'mp41'), True),
            (b'mp42', (b'avc1',), True),
            (b'iso5', (b'iso6', b'mp41'), True),
            (b'avc1', (b'iso6', b'mp42'), True),
            (b'avc1', (b'iso6', b'avc1'), False),
            (b'isom', (b'iso2', b'avc1'), False),
            (b'3gp6', (b'isom', b'iso2', b'avc1'), False),
            (b'3g2b', (b'isom', b'iso2', b'avc1'), False),
            (b'3g2b', (b'isom', b'mp41'), False),
        )
        for major, brands, expected in cases:
            with self.subTest(major=major, brands=brands):
                size = 16 + 4 * len(brands)
                header = struct.pack('>I', size) + b'ftyp' + major + b'\0'*4 + b''.join(brands)
                self.assertIs(video._mp4_header_matches(header), expected)

    def test_mp4_without_version_brand_requires_iso_brands_and_fragment_layout(self):
        movie, fragment, media = (mp4_box(kind) for kind in (b'moov', b'moof', b'mdat'))
        complete = movie + fragment + media
        iso_brands = b'iso5iso6'
        cases = (
            ('iso-major', b'iso5', iso_brands, complete, True),
            ('avc-major', b'avc1', iso_brands, complete, True),
            ('no-movie', b'iso5', iso_brands, fragment + media, False),
            ('no-fragment', b'iso5', iso_brands, movie + media, False),
            ('no-fragment-data', b'iso5', iso_brands, movie + fragment, False),
            ('media-before-fragment', b'iso5', iso_brands, movie + media + fragment, False),
            ('fragment-before-movie', b'iso5', iso_brands, fragment + movie + media, False),
            ('avc-without-iso', b'avc1', b'avc1', complete, False),
            ('quicktime', b'qt  ', iso_brands, complete, False),
            ('3gp', b'3gp6', iso_brands, complete, False),
            ('3g2', b'3g2b', iso_brands, complete, False),
        )
        for label, major, compatible, layout, expected in cases:
            with self.subTest(case=label):
                ftyp = mp4_box(b'ftyp', major + b'\0' * 4 + compatible)
                self.assertIs(video._mp4_header_matches(ftyp + layout), expected)

    def test_mp4_accepts_finalized_iso_layout_with_populated_sample_tables(self):
        def track(tables):
            for kind in (b'stbl', b'minf', b'mdia', b'trak'):
                tables = mp4_box(kind, tables, extended=kind == b'trak')
            return tables

        def movie(tables):
            return mp4_box(b'moov', track(tables))

        def table(kind, count=1):
            prefix = b'\0' * (8 if kind in (b'stsz', b'stz2') else 4)
            return mp4_box(kind, prefix + struct.pack('>I', count) + b'\0' * 12)

        tables = b''.join(map(table, (b'stsd', b'stts', b'stsc')))
        chunks = table(b'stco')
        ordinary = tables + table(b'stsz') + chunks
        media = mp4_box(b'mdat', mp4_box(b'moov') + mp4_box(b'moof') + b'\0' * 65536)
        for label, major, brands, body, expected in (
                ('finalized-hybrid', b'iso5', b'iso5iso6', media + movie(ordinary), True),
                ('compact-tables', b'avc1', b'iso6', movie(tables + table(b'stz2') + table(b'co64')) + media, True),
                ('no-media', b'iso5', b'iso6', movie(ordinary), False),
                ('empty-media', b'iso5', b'iso6', movie(ordinary) + mp4_box(b'mdat'), False),
                ('empty-tables', b'iso5', b'iso6', media + movie(tables + table(b'stsz', 0) + chunks), False),
                ('split-tables', b'iso5', b'iso6',
                 media + mp4_box(b'moov', track(tables) + track(table(b'stsz') + chunks)), False),
                ('misplaced-table', b'iso5', b'iso6', media + mp4_box(b'moov', mp4_box(b'stbl', ordinary)), False),
                ('table-crosses-parent', b'iso5', b'iso6', media + movie(ordinary[:-1]), False),
                ('table-count-missing', b'iso5', b'iso6', media + movie(tables + mp4_box(b'stsz') + chunks), False),
                ('no-later-iso-brand', b'isom', b'isomiso2avc1', media + movie(ordinary), False),
                ('quicktime', b'qt  ', b'iso6', media + movie(ordinary), False),
                ('3gp', b'3gp6', b'iso6', media + movie(ordinary), False),
                ('3g2', b'3g2b', b'iso6', media + movie(ordinary), False)):
            with self.subTest(case=label):
                ftyp = mp4_box(b'ftyp', major + b'\0' * 4 + brands)
                self.assertIs(video._mp4_header_matches(ftyp + body), expected)

        ftyp = mp4_box(b'ftyp', b'iso5' + b'\0' * 4 + b'iso6')
        padding = mp4_box(b'free') * (video.MAX_CONTAINER_BOXES - 12)
        for extra, expected in ((b'', True), (mp4_box(b'free'), False)):
            data = ftyp + media + movie(padding + extra + ordinary)
            stream = ObservedReads(data)
            self.assertIs(video._mp4_file_matches(stream, len(data)), expected)
            self.assertLessEqual(sum(length for _, length in stream.reads), video.MAX_CONTAINER_HEADER_BYTES)

        final_movie = media + movie(ordinary)
        stream = ObservedReads(ftyp + final_movie)
        self.assertTrue(video._mp4_file_matches(stream, len(ftyp + final_movie)))
        bytes_read = sum(length for _, length in stream.reads)
        available = video.MAX_CONTAINER_HEADER_BYTES - bytes_read
        for extra, expected in ((0, True), (4, False)):
            padded_type = mp4_box(b'ftyp', ftyp[8:] + b'iso6' * ((available + extra) // 4))
            data = padded_type + final_movie
            stream = ObservedReads(data)
            self.assertIs(video._mp4_file_matches(stream, len(data)), expected)
            self.assertEqual(sum(length for _, length in stream.reads), video.MAX_CONTAINER_HEADER_BYTES)

    def test_simulated_verifier_accepts_avc_major_with_mp41_compatibility(self):
        artifact = self.root / 'avc-major.mp4'
        artifact.write_bytes(struct.pack('>I4s4sI4s4s', 24, b'ftyp', b'avc1', 0, b'iso6', b'mp41'))
        with patch.object(video, '_binary', return_value=sys.executable), \
             patch.object(video, '_run', side_effect=self._simulated_verification_records()):
            receipt = video.verify_export(artifact, self.request)
        self.assertIs(receipt['verified'], True)
        self.assertEqual(receipt['artifact_sha256'], video.file_hash(artifact))

    def test_mp4_identity_walks_complete_top_level_extents(self):
        type_data = b'isom' + b'\0' * 4 + b'mp41'
        cases = (
            ('large-leading-free', mp4_box(b'free', b'\0' * 65528) + SIMULATED_MP4_FTYP, True),
            ('skip-and-wide', mp4_box(b'skip') + mp4_box(b'wide') + SIMULATED_MP4_FTYP, True),
            ('extended', mp4_box(b'free', extended=True) + mp4_box(b'ftyp', type_data, extended=True)
             + mp4_box(b'mdat', b'\0' * 65536, extended=True), True),
            ('final-media-to-eof', SIMULATED_MP4_FTYP + mp4_box(b'mdat', b'\0' * 65536, to_eof=True), True),
            ('type-to-eof', mp4_box(b'ftyp', type_data, to_eof=True), True),
            ('free-to-eof-has-no-type', mp4_box(b'free', SIMULATED_MP4_FTYP, to_eof=True), False),
            ('repeated-type', SIMULATED_MP4_FTYP + SIMULATED_MP4_FTYP, False),
            ('conflicting-type-after-media', SIMULATED_MP4_FTYP + mp4_box(b'mdat', b'\0' * 65536)
             + mp4_box(b'ftyp', b'qt  ' + b'\0' * 4 + b'mp41'), False),
            ('trailing-partial-header', SIMULATED_MP4_FTYP + b'\0' * 7, False),
            ('short-extent', SIMULATED_MP4_FTYP + struct.pack('>I4s', 7, b'free'), False),
            ('past-eof', SIMULATED_MP4_FTYP + struct.pack('>I4s', 1000, b'mdat'), False),
            ('partial-extended', SIMULATED_MP4_FTYP + struct.pack('>I4s', 1, b'mdat') + b'\0' * 7, False),
            ('short-extended', SIMULATED_MP4_FTYP + struct.pack('>I4sQ', 1, b'mdat', 15), False),
            ('oversized-extended', SIMULATED_MP4_FTYP + struct.pack('>I4sQ', 1, b'mdat', 2**64 - 1), False),
        )
        artifact = self.root / 'top-level-boxes.mp4'
        for label, data, expected in cases:
            with self.subTest(case=label):
                self.assertIs(video._mp4_header_matches(data), expected)
                artifact.write_bytes(data)
                if expected:
                    video._check_container_header(artifact, 'mp4')
                else:
                    with self.assertRaisesRegex(ValueError, 'encoded container mismatch'):
                        video._check_container_header(artifact, 'mp4')

    def test_mp4_identity_has_independent_header_count_and_read_byte_budgets(self):
        max_bytes = video.MAX_CONTAINER_HEADER_BYTES
        max_boxes = video.MAX_CONTAINER_BOXES
        exact_type = mp4_box(b'ftyp', b'mp41' + b'\0' * (max_bytes - 12))
        cases = (
            ('header-limit', SIMULATED_MP4_FTYP + mp4_box(b'free') * (max_boxes - 1), True),
            ('over-header-limit', SIMULATED_MP4_FTYP + mp4_box(b'free') * max_boxes, False),
            ('byte-limit', exact_type, True),
            ('over-byte-limit', mp4_box(b'ftyp', b'mp41' + b'\0' * (max_bytes - 8)), False),
            ('no-budget-after-type', exact_type + mp4_box(b'free'), False),
            ('skipped-media', SIMULATED_MP4_FTYP + mp4_box(b'mdat', b'\0' * (2 * max_bytes)), True),
        )
        for label, data, expected in cases:
            with self.subTest(case=label):
                stream = ObservedReads(data)
                self.assertIs(video._mp4_file_matches(stream, len(data)), expected)
                lookahead = 8 if label == 'no-budget-after-type' else 0
                self.assertLessEqual(sum(length for _, length in stream.reads), max_bytes + lookahead)
                self.assertTrue(all(0 <= length <= max_bytes for _, length in stream.reads))
                if label == 'over-header-limit':
                    # One ftyp payload read and one rejected classification lookahead.
                    self.assertEqual(len(stream.reads), max_boxes + 2)
                if label == 'skipped-media':
                    self.assertEqual(stream.reads, [(0, 8), (8, 12), (20, 8)])

    def test_mp4_fragment_headers_preserve_the_independent_metadata_budget(self):
        fragment = mp4_box(b'moof', extended=True) + mp4_box(b'mdat', extended=True)
        full = SIMULATED_MP4_FTYP + fragment * video.MAX_FRAMES
        self.assertTrue(video._mp4_header_matches(full))
        self.assertFalse(video._mp4_header_matches(full + mp4_box(b'moof')))
        self.assertFalse(video._mp4_header_matches(full + SIMULATED_MP4_FTYP))
        padding = mp4_box(b'free') * (video.MAX_CONTAINER_BOXES - 1)
        self.assertTrue(video._mp4_header_matches(full + padding))
        self.assertTrue(video._mp4_header_matches(SIMULATED_MP4_FTYP + padding + fragment))
        self.assertFalse(video._mp4_header_matches(full + padding + mp4_box(b'free')))

    def test_mp4_dash_segment_indexes_use_the_per_frame_fragment_allowance(self):
        fragment = (mp4_box(b'sidx', extended=True) + mp4_box(b'moof', extended=True)
                    + mp4_box(b'mdat', extended=True))
        full = SIMULATED_MP4_FTYP + fragment * video.MAX_FRAMES
        self.assertTrue(video._mp4_header_matches(full))
        for kind in (b'sidx', b'moof', b'mdat'):
            with self.subTest(over_limit=kind):
                self.assertFalse(video._mp4_header_matches(full + mp4_box(kind)))
        padding = mp4_box(b'free') * (video.MAX_CONTAINER_BOXES - 1)
        self.assertTrue(video._mp4_header_matches(full + padding))
        self.assertFalse(video._mp4_header_matches(full + padding + mp4_box(b'free')))
        # An index cannot stand in for the required leading file type.
        self.assertFalse(video._mp4_header_matches(mp4_box(b'sidx') + SIMULATED_MP4_FTYP))

    def test_mp4_producer_reference_times_have_an_independent_fragment_allowance(self):
        fragment = (mp4_box(b'sidx') + mp4_box(b'prft', extended=True)
                    + mp4_box(b'moof') + mp4_box(b'mdat'))
        padding = mp4_box(b'free') * (video.MAX_CONTAINER_BOXES - 1)
        full = SIMULATED_MP4_FTYP + padding + fragment * video.MAX_FRAMES
        self.assertTrue(video._mp4_header_matches(full))
        self.assertFalse(video._mp4_header_matches(full + mp4_box(b'prft')))
        self.assertFalse(video._mp4_header_matches(full + mp4_box(b'free')))
        self.assertFalse(video._mp4_header_matches(mp4_box(b'prft') + SIMULATED_MP4_FTYP))

    def test_mp4_dash_segment_types_have_an_independent_fragment_allowance(self):
        init = SIMULATED_MP4_FTYP + mp4_box(b'moov')
        styp = mp4_box(b'styp', b'msdh' + b'\0' * 4 + b'msdhmsix', extended=True)
        segment = styp + mp4_box(b'sidx') + mp4_box(b'moof') + mp4_box(b'mdat')
        padding = mp4_box(b'free') * (video.MAX_CONTAINER_BOXES - 2)
        self.assertTrue(video._mp4_header_matches(init + segment * video.MAX_CONTAINER_BOXES))
        full = init + padding + segment * video.MAX_FRAMES
        self.assertTrue(video._mp4_header_matches(full))
        self.assertFalse(video._mp4_header_matches(full + styp))
        self.assertFalse(video._mp4_header_matches(full + mp4_box(b'free')))
        self.assertFalse(video._mp4_header_matches(segment))
        self.assertFalse(video._mp4_header_matches(styp + init))

    def _simulated_verification_records(self):
        # Portable contract fixtures: these records do not establish real media
        # probing or decoding. The optional suite executes those processes.
        probe = {'streams': [{'codec_type': 'video', 'codec_name': 'h264', 'pix_fmt': 'yuv420p',
            'width': 64, 'height': 48, 'nb_read_frames': '6', 'sample_aspect_ratio': '1:1',
            'display_aspect_ratio': '4:3', 'avg_frame_rate': '24/1', 'time_base': '1/12288'}],
            'format': {'format_name': 'mp4', 'duration': '0.25'}}
        timeline = {'frames': [{'best_effort_timestamp': i * 512} for i in range(6)]}
        return [dict(command=['simulated-probe'], exit_status=0, stdout=json.dumps(probe), stderr=''),
                dict(command=['simulated-timeline'], exit_status=0, stdout=json.dumps(timeline), stderr=''),
                dict(command=['simulated-decode'], exit_status=0, stdout='', stderr='')]

    def test_simulated_launch_errors_keep_prior_stages_and_cli_evidence(self):
        import contextlib, io
        artifact = self.root / 'launch-fixture.mp4'
        artifact.write_bytes(b'portable simulated artifact')
        request_path = self.root / 'launch-request.json'
        request_path.write_text(json.dumps(self.request))
        original_run = video._run
        private_tool = str(self.root / 'SYNTHETIC_PRIVATE_TOOL_DIRECTORY' / 'ffmpeg')
        for stage_index, stage in enumerate(('probe', 'timeline', 'decode')):
            for error_number in (errno.ENOEXEC, errno.EACCES, errno.ENOENT):
                for cli in (False, True):
                    records = iter(self._simulated_verification_records()[:stage_index])
                    def run(command, limits, **options):
                        observed = next(records, None)
                        return observed if observed is not None else original_run(command, limits, **options)
                    with self.subTest(stage=stage, errno=error_number, cli=cli), \
                         patch.object(video, '_binary', return_value=private_tool), \
                         patch.object(video, '_run', side_effect=run), \
                         patch.object(subprocess, 'Popen', side_effect=OSError(error_number, 'fixture launch failure', private_tool)):
                        if cli:
                            transcript = io.StringIO()
                            with patch.object(sys, 'argv', ['silent_video', 'verify-export', str(artifact),
                                '--request', str(request_path), '--require-silent']), \
                                 contextlib.redirect_stdout(transcript), self.assertRaises(SystemExit) as exited:
                                video.main()
                            self.assertEqual(exited.exception.code, 1)
                            evidence = json.loads(transcript.getvalue())
                        else:
                            with self.assertRaises(ValueError) as failed:
                                video.verify_export(artifact, self.request)
                            evidence = failed.exception.evidence
                            self.assertNotIn('SYNTHETIC_PRIVATE_TOOL_DIRECTORY', str(failed.exception))
                        self.assertFalse(evidence['verified'])
                        self.assertEqual(evidence['artifact_sha256'], video.file_hash(artifact))
                        self.assertEqual(evidence['request_sha256'], video._digest(self.request))
                        self.assertEqual(evidence['source_manifest_sha256'], video._digest(self.source))
                        self.assertEqual(evidence['artifact_sha256_scope'], 'verification-snapshot')
                        self.assertNotIn('SYNTHETIC_PRIVATE_TOOL_DIRECTORY', json.dumps(evidence))
                        observed = evidence[stage]
                        self.assertIs(observed['started'], False)
                        self.assertEqual(observed['launch_error']['errno'], error_number)
                        self.assertNotIn('exit_status', observed)
                        self.assertEqual(observed['stdout'], '')
                        self.assertEqual(observed['stderr'], '')
                        for prior in ('probe', 'timeline')[:stage_index]:
                            self.assertEqual(evidence[prior]['exit_status'], 0)
                        if stage_index == 0:
                            self.assertNotIn('video_stream_count', evidence)
                        for later in ('probe', 'timeline', 'decode')[stage_index+1:]:
                            self.assertNotIn(later, evidence)

    def test_simulated_caller_artifact_rerecheck_keeps_snapshot_evidence(self):
        import contextlib, io
        request = deepcopy(self.request)
        request['limits']['max_output_bytes'] = 1024
        request_path = self.root / 'reread-request.json'
        request_path.write_text(json.dumps(request))
        artifact = self.root / 'SYNTHETIC_PRIVATE_ARTIFACT.mp4'
        original_bytes = SIMULATED_MP4_FTYP + mp4_box(b'free', b'portable simulated artifact')
        for mutation in ('changed', 'oversized', 'removed', 'unchanged'):
            for cli in (False, True):
                artifact.write_bytes(original_bytes)
                records = iter(self._simulated_verification_records())
                def run(command, limits, **options):
                    observed = next(records)
                    if observed['command'] == ['simulated-decode']:
                        if mutation == 'changed': artifact.write_bytes(b'revised caller bytes')
                        elif mutation == 'oversized': artifact.write_bytes(b'x' * 1025)
                        elif mutation == 'removed': artifact.unlink()
                    return observed
                with self.subTest(mutation=mutation, cli=cli), \
                     patch.object(video, '_binary', return_value=sys.executable), patch.object(video, '_run', side_effect=run):
                    if cli:
                        transcript = io.StringIO()
                        with patch.object(sys, 'argv', ['silent_video', 'verify-export', str(artifact),
                            '--request', str(request_path), '--require-silent']), contextlib.redirect_stdout(transcript):
                            if mutation == 'unchanged': video.main()
                            else:
                                with self.assertRaises(SystemExit) as exited: video.main()
                                self.assertEqual(exited.exception.code, 1)
                        evidence = json.loads(transcript.getvalue())
                    elif mutation == 'unchanged':
                        evidence = video.verify_export(artifact, request)
                    else:
                        with self.assertRaises(ValueError) as failed: video.verify_export(artifact, request)
                        evidence = failed.exception.evidence
                    self.assertEqual(evidence['verified'], mutation == 'unchanged')
                    self.assertEqual(evidence['artifact_sha256'], hashlib.sha256(original_bytes).hexdigest())
                    self.assertEqual(evidence['request_sha256'], video._digest(request))
                    self.assertEqual(evidence['source_manifest_sha256'], video._digest(self.source))
                    for stage in ('probe', 'timeline', 'decode'):
                        self.assertEqual(evidence[stage]['exit_status'], 0)
                    if mutation != 'unchanged':
                        self.assertEqual(evidence['artifact_sha256_scope'], 'verification-snapshot')
                        self.assertEqual(evidence['artifact_bytes'], len(original_bytes))
                        self.assertNotIn('SYNTHETIC_PRIVATE_ARTIFACT', json.dumps(evidence))

    def test_nonzero_command_retains_structured_evidence(self):
        command=[sys.executable,'-c',"import sys; print('fixture stdout'); print('fixture stderr',file=sys.stderr); sys.exit(7)"]
        with self.assertRaises(ValueError) as failed:
            video._run(command,video.DEFAULT_LIMITS)
        raw=failed.exception.evidence['command_failure']
        self.assertEqual(raw['command'],[Path(command[0]).name,*command[1:]])
        self.assertEqual(raw['exit_status'],7)
        self.assertIn('fixture stdout',raw['stdout'])
        self.assertIn('fixture stderr',raw['stderr'])

    def test_timeout_and_log_ceiling_preserve_bounded_observations(self):
        cases=[("import sys,time; print('before timeout',flush=True); time.sleep(10)",
                dict(video.DEFAULT_LIMITS,timeout_seconds=.2),'timeout'),
               ("import sys; sys.stdout.write('x'*8192); sys.stderr.write('y'*8192)",
                dict(video.DEFAULT_LIMITS,max_log_bytes=1024),'evidence byte budget')]
        for script,limits,reason in cases:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError,reason) as failed:
                    video._run([sys.executable,'-c',script],limits)
                raw=failed.exception.evidence['command_failure']
                self.assertIsInstance(raw['exit_status'],int)
                for field in ('stdout','stderr'):
                    self.assertLessEqual(len(raw[field].encode()),limits['max_log_bytes'])
                if reason=='timeout':
                    self.assertIn('before timeout',raw['stdout'])
                    self.assertTrue(raw['timed_out'])
                else:
                    self.assertTrue(raw['stdout_truncated'])
                    self.assertTrue(raw['stderr_truncated'])

    def test_launch_failure_has_no_invented_process_observations(self):
        import errno
        command = [str(self.root / 'synthetic-private-tool-dir' / 'ffmpeg'), '-version']
        for code in (errno.ENOENT, errno.EACCES, errno.ENOEXEC):
            with self.subTest(code=code), patch.object(video.subprocess, 'Popen',
                    side_effect=OSError(code, 'synthetic launch refusal', command[0])):
                with self.assertRaisesRegex(ValueError, 'launch failed') as failed:
                    video._run(command, video.DEFAULT_LIMITS)
            record = failed.exception.evidence['command_failure']
            self.assertEqual(record['launch_error'], {'errno': code})
            self.assertEqual(record['command'], ['ffmpeg', '-version'])
            self.assertIs(record['started'], False)
            self.assertEqual((record['stdout'], record['stderr']), ('', ''))
            for field in ('exit_status', 'timed_out'):
                self.assertNotIn(field, record)
            self.assertNotIn('synthetic-private-tool-dir',
                             str(failed.exception) + json.dumps(failed.exception.evidence))

    def test_malformed_successful_probe_survives_python_and_cli_failure(self):
        import contextlib,io
        artifact=self.root/'corrupt.mp4';artifact.write_bytes(b'synthetic malformed media')
        request_path=self.root/'request.json';request_path.write_text(json.dumps(self.request))
        for payload in ('not json','[]','{"streams":null}','{"streams":[1]}'):
            raw=dict(command=['fixture-ffprobe'],exit_status=0,stdout=payload,stderr='fixture diagnostic')
            with self.subTest(payload=payload),patch.object(video,'_binary',return_value=sys.executable),patch.object(video,'_run',return_value=raw):
                with self.assertRaises(ValueError) as failed:
                    video.verify_export(artifact,self.request)
                evidence=failed.exception.evidence
                self.assertEqual(evidence['probe'],raw)
                self.assertEqual(evidence['artifact_sha256'],hashlib.sha256(artifact.read_bytes()).hexdigest())
                self.assertEqual(evidence['request_sha256'],video._digest(self.request))
                for field in ('video_stream_count','audio_stream_count','other_stream_count'):
                    self.assertNotIn(field,evidence)
                transcript=io.StringIO()
                with patch.object(sys,'argv',['silent_video','verify-export',str(artifact),'--request',str(request_path),'--require-silent']),contextlib.redirect_stdout(transcript),self.assertRaises(SystemExit) as exit_result:
                    video.main()
                self.assertEqual(exit_result.exception.code,1)
                report=json.loads(transcript.getvalue())
                self.assertFalse(report['verified'])
                self.assertEqual(report['probe'],raw)
                for field in ('video_stream_count','audio_stream_count','other_stream_count'):
                    self.assertNotIn(field,report)

    def test_probe_field_types_preserve_python_and_cli_failure_evidence(self):
        import contextlib,io
        artifact=self.root/'probe-fields.mp4';artifact.write_bytes(b'synthetic fixture')
        request_path=self.root/'request.json';request_path.write_text(json.dumps(self.request))
        valid={'streams':[{'codec_type':'video','codec_name':'h264','pix_fmt':'yuv420p',
                           'width':64,'height':48,'nb_read_frames':'6','sample_aspect_ratio':'1:1',
                           'display_aspect_ratio':'4:3'}],
               'format':{'format_name':'mp4','duration':'0.25'}}
        for key,value in [('display_aspect_ratio',[]),('display_aspect_ratio',None),('nb_read_frames',float('inf'))]:
            payload=deepcopy(valid);payload['streams'][0][key]=value
            raw=dict(command=['fixture-ffprobe'],exit_status=0,stdout=json.dumps(payload),stderr='')
            with self.subTest(field=key,value=value),patch.object(video,'_binary',return_value=sys.executable),patch.object(video,'_run',return_value=raw):
                with self.assertRaises(ValueError) as failed:
                    video.verify_export(artifact,self.request)
                self.assertEqual(failed.exception.evidence['probe'],raw)
                self.assertEqual(failed.exception.evidence['artifact_sha256'],video.file_hash(artifact))
                transcript=io.StringIO()
                with patch.object(sys,'argv',['silent_video','verify-export',str(artifact),'--request',str(request_path),'--require-silent']),contextlib.redirect_stdout(transcript),self.assertRaises(SystemExit) as exit_result:
                    video.main()
                self.assertEqual(exit_result.exception.code,1)
                report=json.loads(transcript.getvalue())
                self.assertFalse(report['verified'])
                self.assertEqual(report['probe'],raw)
                self.assertEqual(report['artifact_sha256'],video.file_hash(artifact))

    def test_invalid_utf8_normalization_marks_clipping_without_allowing_stdout(self):
        limits=dict(video.DEFAULT_LIMITS,max_log_bytes=1024)
        for field,status in [('stderr',7),('stdout',0)]:
            script="import sys; sys.%s.buffer.write(bytes([255])*400); sys.exit(%d)" % (field,status)
            with self.subTest(field=field):
                with self.assertRaises(ValueError) as failed:
                    video._run([sys.executable,'-c',script],limits)
                raw=failed.exception.evidence['command_failure']
                self.assertTrue(raw[field+'_truncated'])
                self.assertEqual(raw[field],'\ufffd'*341)
                self.assertEqual(len(raw[field].encode()),1023)
                self.assertEqual(raw['exit_status'],status)
                if field=='stdout':
                    self.assertIn('invalid UTF-8',str(failed.exception))


    def test_unknown_probe_stream_types_never_invent_stream_counts(self):
        import contextlib,io
        artifact=self.root/'unknown-type.mp4';artifact.write_bytes(b'synthetic fixture')
        request_path=self.root/'request.json';request_path.write_text(json.dumps(self.request))
        for stream in ({},{'codec_type':None},{'codec_type':[]},{'codec_type':'unknown'},{'codec_type':'invented'}):
            raw=dict(command=['fixture-ffprobe'],exit_status=0,stdout=json.dumps({'streams':[stream]}),stderr='')
            with self.subTest(stream=stream),patch.object(video,'_binary',return_value=sys.executable),patch.object(video,'_run',return_value=raw):
                with self.assertRaises(ValueError) as failed:
                    video.verify_export(artifact,self.request)
                evidence=failed.exception.evidence
                self.assertEqual(evidence['probe'],raw)
                for field in ('video_stream_count','audio_stream_count','other_stream_count'):
                    self.assertNotIn(field,evidence)
                transcript=io.StringIO()
                with patch.object(sys,'argv',['silent_video','verify-export',str(artifact),'--request',str(request_path),'--require-silent']),contextlib.redirect_stdout(transcript),self.assertRaises(SystemExit) as exit_result:
                    video.main()
                self.assertEqual(exit_result.exception.code,1)
                report=json.loads(transcript.getvalue())
                self.assertEqual(report['probe'],raw)
                self.assertFalse(report['verified'])
                for field in ('video_stream_count','audio_stream_count','other_stream_count'):
                    self.assertNotIn(field,report)

    def test_strict_decode_rejects_truncated_whitespace_diagnostics(self):
        artifact = self.root / 'decode-contract.mp4'
        artifact.write_bytes(b'synthetic contract fixture; not native media evidence')
        probe = {'streams': [{'codec_type': 'video', 'codec_name': 'h264', 'pix_fmt': 'yuv420p',
            'width': 64, 'height': 48, 'nb_read_frames': '6', 'sample_aspect_ratio': '1:1',
            'display_aspect_ratio': '4:3', 'avg_frame_rate': '24/1', 'time_base': '1/12288'}],
            'format': {'format_name': 'mp4', 'duration': '0.25'}}
        timeline = {'frames': [{'best_effort_timestamp': i * 512} for i in range(6)]}
        records = [dict(command=['fixture-probe'], exit_status=0, stdout=json.dumps(probe), stderr=''),
                   dict(command=['fixture-timeline'], exit_status=0, stdout=json.dumps(timeline), stderr=''),
                   dict(command=['fixture-decode'], exit_status=0, stdout='', stderr=' \t ', stderr_truncated=True)]
        with patch.object(video, '_binary', return_value=sys.executable), patch.object(video, '_run', side_effect=records):
            with self.assertRaisesRegex(ValueError, 'truncated') as failed:
                video.verify_export(artifact, self.request)
        self.assertTrue(failed.exception.evidence['decode']['stderr_truncated'])

    def test_simulated_native_text_uses_public_tool_roles(self):
        marker = 'SYNTHETIC_PRIVATE_TOOL_BASENAME'
        for stage, role in (('probe', 'ffprobe'), ('timeline', 'ffprobe'), ('decode', 'ffmpeg')):
            # Synthetic transcript text checks redaction only. The separate
            # native suite verifies the real executable and JSON entry points.
            executable = str(self.root / (marker + '-' + role))
            raw = {'command': [executable], 'exit_status': 1,
                   'stdout': '', 'stderr': 'cannot run ' + executable}
            with self.subTest(stage=stage):
                evidence, message = video._failure_diagnostics({stage: raw}, 'cannot run ' + executable, 1024)
                self.assertEqual(evidence[stage]['command'][0], role)
                self.assertNotIn(marker, json.dumps(evidence) + message)
                self.assertIn('cannot run', evidence[stage]['stderr'])
                self.assertIn('cannot run', message)

    def test_truncated_command_path_prefixes_are_redacted_at_capture_boundary(self):
        marker = 'SYNTHETIC_PRIVATE_PATH_FRAGMENT'
        path = str(self.root / marker / 'nested-folder' / 'artifact.mp4')
        for cut in (1, 4, len(path) - len('artifact.mp4') - 3, len(path) - 2):
            raw = dict(command=[sys.executable, path], exit_status=1, stdout='',
                       stderr='fixture diagnostic: ' + path[:cut], stderr_truncated=True)
            with self.subTest(cut=cut):
                evidence, message = video._failure_diagnostics({'probe': raw}, 'failed', 1024)
                self.assertNotIn(marker, json.dumps(evidence))
                self.assertNotIn(path[:cut], evidence['probe']['stderr'])
                self.assertIn('<media-path-truncated>', evidence['probe']['stderr'])
                self.assertTrue(evidence['probe']['stderr_truncated'])
                self.assertLessEqual(len(evidence['probe']['stderr'].encode()), 1024)

    def test_incomplete_utf8_capture_does_not_hide_known_path_prefixes(self):
        marker = 'SYNTHETIC_UNICODE_COMMAND_PATH'
        for pad in range(4):
            path = self.root / (marker + 'x' * pad)
            for index in range(6):
                path = path / (str(index) + '\U0001f600' * 45)
            command = [sys.executable, '-c', 'import sys; sys.stderr.write(sys.argv[1]); sys.exit(7)', str(path)]
            with self.subTest(pad=pad), self.assertRaises(ValueError) as failed:
                video._run(command, dict(video.DEFAULT_LIMITS, max_log_bytes=1024))
            record = failed.exception.evidence['command_failure']
            self.assertNotIn(marker, json.dumps(failed.exception.evidence) + str(failed.exception))
            self.assertTrue(record['stderr_truncated'])
            self.assertIn('<media-path-truncated>', record['stderr'])
            self.assertLessEqual(len(record['stderr'].encode()), 1024)

    def test_filesystem_byte_spelling_is_redacted_after_diagnostic_decoding(self):
        marker = 'SYNTHETIC_FILESYSTEM_BYTE_PATH'
        path = self.root / (marker + '\udcff')
        for index in range(6):
            path /= str(index) + 'x' * 180
        path /= 'artifact.mp4'
        displayed = os.fsencode(str(path)).decode('utf-8', 'replace')
        for truncated in (False, True):
            transcript = displayed[:150] if truncated else displayed + ': synthetic error'
            evidence = {'probe': {'command': [sys.executable, str(path)], 'exit_status': 1,
                                 'stdout': '', 'stderr': transcript, 'stderr_truncated': truncated}}
            with self.subTest(truncated=truncated):
                result, message = video._failure_diagnostics(evidence, transcript, 1024)
                self.assertNotIn(marker, json.dumps(result) + message)
                self.assertLessEqual(len(result['probe']['stderr'].encode()), 1024)

    def test_probe_and_timeline_nesting_errors_keep_python_and_cli_evidence(self):
        import contextlib, io
        artifact = self.root / 'nested-probe.mp4'
        artifact.write_bytes(b'synthetic parser contract fixture')
        request_path = self.root / 'nested-request.json'
        request_path.write_text(json.dumps(self.request))
        depth = max(10000, 4 * sys.getrecursionlimit())
        nested = '[' * depth + '0' + ']' * depth
        self.assertLess(len(nested), self.request['limits']['max_log_bytes'])
        with self.assertRaises(RecursionError):
            json.loads(nested)
        probe = {'streams': [{'codec_type': 'video', 'codec_name': 'h264', 'pix_fmt': 'yuv420p',
            'width': 64, 'height': 48, 'nb_read_frames': '6', 'sample_aspect_ratio': '1:1',
            'display_aspect_ratio': '4:3', 'avg_frame_rate': '24/1', 'time_base': '1/12288'}],
            'format': {'format_name': 'mp4', 'duration': '0.25'}}
        observed = dict(command=['fixture-probe'], exit_status=0, stdout=json.dumps(probe), stderr='')
        for stage in ('probe', 'timeline'):
            raw = dict(command=['fixture-' + stage], exit_status=0,
                       stdout=nested if stage == 'probe' else '{"frames":' + nested + '}', stderr='')
            records = [raw] if stage == 'probe' else [observed, raw]
            with self.subTest(stage=stage), patch.object(video, '_binary', return_value=sys.executable):
                with patch.object(video, '_run', side_effect=records), self.assertRaises(ValueError) as failed:
                    video.verify_export(artifact, self.request)
                self.assertEqual(failed.exception.evidence[stage], raw)
                self.assertEqual(failed.exception.evidence['artifact_sha256'], video.file_hash(artifact))
                transcript = io.StringIO()
                with patch.object(video, '_run', side_effect=records), patch.object(sys, 'argv',
                        ['silent_video', 'verify-export', str(artifact), '--request', str(request_path), '--require-silent']), \
                        contextlib.redirect_stdout(transcript), self.assertRaises(SystemExit) as stopped:
                    video.main()
                self.assertEqual(stopped.exception.code, 1)
                report = json.loads(transcript.getvalue())
                self.assertFalse(report['verified'])
                self.assertEqual(report[stage], raw)

    def test_recognized_unwanted_stream_types_remain_counted_and_rejected(self):
        artifact=self.root/'extra-stream.mp4';artifact.write_bytes(b'synthetic fixture')
        for codec_type in ('subtitle','data','attachment'):
            raw=dict(command=['fixture-ffprobe'],exit_status=0,stdout=json.dumps({'streams':[{'codec_type':'video'},{'codec_type':codec_type}]}),stderr='')
            with self.subTest(codec_type=codec_type),patch.object(video,'_binary',return_value=sys.executable),patch.object(video,'_run',return_value=raw):
                with self.assertRaises(ValueError) as failed:
                    video.verify_export(artifact,self.request)
                self.assertEqual(failed.exception.evidence['video_stream_count'],1)
                self.assertEqual(failed.exception.evidence['audio_stream_count'],0)
                self.assertEqual(failed.exception.evidence['other_stream_count'],1)
                self.assertEqual(failed.exception.evidence['probe'],raw)

    def test_committed_schema_parity(self):
        root = Path(__file__).resolve().parents[1] / 'schemas' / 'silent-video-v1'
        actual = video.schemas()
        self.assertEqual(set(path.stem.removesuffix('.schema') for path in root.glob('*.schema.json')),
                         set(actual))
        for name, schema in actual.items():
            self.assertEqual(json.loads((root / (name + '.schema.json')).read_text()), schema)

    def test_default_request_is_explicitly_audio_forbidden(self):
        self.assertEqual(self.request['audio'], {'policy': 'forbidden'})
        self.assertEqual(self.request['profile'], 'h264-mp4')
        video.validate_request(self.request)

    def test_blender_manifest_requires_integer_v1(self):
        manifest = {'schema_version': 1, 'kind': 'blender-frame-manifest',
                    'engine': 'CYCLES', 'fps': self.source['fps'],
                    'frames': self.source['frames']}
        adapted = video.source_from_blender_manifest(self.root, manifest)
        self.assertEqual(adapted['origin'], 'blender3d')
        self.assertEqual(adapted['frames'], self.source['frames'])
        for version in (2, True, 1.0, '1'):
            with self.subTest(version=version):
                with self.assertRaisesRegex(ValueError, 'unsupported Blender frame manifest'):
                    video.source_from_blender_manifest(
                        self.root, dict(manifest, schema_version=version)
                    )

    def test_audio_policy_cannot_be_relaxed_or_silence_substituted(self):
        for policy in ('silent', 'muted', 'optional', 'allowed', None):
            with self.subTest(policy=policy):
                value = deepcopy(self.request)
                value['audio']['policy'] = policy
                with self.assertRaises(ValueError):
                    video.validate_request(value)

    def test_unknown_fields_and_injected_flags_are_rejected(self):
        for key, value in [('ffmpeg_args', ['-map', '1:a']),
                           ('audio_input', 'speech.wav'),
                           ('codec', 'copy'), ('container', 'mkv')]:
            with self.subTest(key=key):
                request = deepcopy(self.request)
                request[key] = value
                with self.assertRaises(ValueError):
                    video.validate_request(request)

    def test_unsupported_or_injected_profile_is_rejected(self):
        for profile in ('h264', 'h264-mp4 -map 1:a', '../mp4', 'audio-mp4', ''):
            with self.subTest(profile=profile):
                with self.assertRaises(ValueError):
                    video.make_request(self.source, profile=profile)

    def test_invalid_exact_fps_is_rejected(self):
        for fps in ({'numerator': 0, 'denominator': 1},
                    {'numerator': 24, 'denominator': 0},
                    {'numerator': True, 'denominator': 1},
                    {'numerator': 24.0, 'denominator': 1},
                    {'numerator': 24, 'denominator': 1, 'extra': 1}):
            with self.subTest(fps=fps):
                with self.assertRaises(ValueError):
                    video.build_source(self.root, self.paths, fps=fps,
                                       origin='synthetic')

    def test_unsafe_source_paths_fail_before_media_execution(self):
        for path in ('../outside.png', '/tmp/outside.png', 'C:\\outside.png',
                     'sub/../../outside.png'):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    video.build_source(self.root, [path],
                                       fps={'numerator': 24, 'denominator': 1},
                                       origin='synthetic')

    def test_symlink_source_is_rejected(self):
        link = self.root / 'linked.png'
        try:
            link.symlink_to(self.root / self.paths[0])
        except (OSError, NotImplementedError):
            self.skipTest('OS does not permit test symlink creation')
        with self.assertRaises(ValueError):
            video.build_source(self.root, ['linked.png'],
                               fps={'numerator': 24, 'denominator': 1},
                               origin='synthetic')

    def test_non_image_source_is_rejected(self):
        (self.root / 'pretend.png').write_bytes(b'not an image')
        with self.assertRaises(ValueError):
            video.build_source(self.root, ['pretend.png'],
                               fps={'numerator': 24, 'denominator': 1},
                               origin='synthetic')

    def test_high_precision_png_is_rejected_before_lossy_pillow_decode(self):
        for color_type, pixel in ((2, b'\x12\x34\x56\x78\x9a\xbc'),
                                  (6, b'\x12\x34\x56\x78\x9a\xbc\xff\x00')):
            # Real 16-bit PNGs; ff00 alpha is nonopaque but Pillow presents
            # it as 255 after reducing precision to RGBA8.
            raw = b'\x00' + pixel * 2
            png = (b'\x89PNG\r\n\x1a\n' +
                   chunk(b'IHDR', struct.pack('>IIBBBBB', 2, 2, 16, color_type, 0, 0, 0)) +
                   chunk(b'IDAT', zlib.compress(raw * 2)) + chunk(b'IEND', b''))
            path = self.root / ('precision-%d.png' % color_type)
            path.write_bytes(png)
            with self.subTest(color_type=color_type):
                with Image.open(path) as im:
                    im.load()
                    self.assertIn(im.mode, ('RGB', 'RGBA'))
                with self.assertRaisesRegex(ValueError, '8-bit'):
                    video.build_source(self.root, [path.name],
                                       fps={'numerator': 24, 'denominator': 1})

    def test_repeated_png_header_is_rejected_before_decode(self):
        def header(width=4, height=2, depth=8):
            return chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, depth, 6, 0, 0, 0))
        signature, end = b'\x89PNG\r\n\x1a\n', chunk(b'IEND', b'')
        note = chunk(b'tEXt', b'note\x00IHDR')
        eight = chunk(b'IDAT', zlib.compress((b'\x00' + b'\x12\x56\x9a\xff' * 4) * 2))
        # Alpha ff00 is nonopaque, but Pillow reduces it to 255.
        sixteen = chunk(b'IDAT', zlib.compress((b'\x00' + bytes.fromhex('123456789abcff00') * 4) * 2))
        path = self.root / 'headers.png'

        def build(data):
            path.write_bytes(data)
            return video.build_source(self.root, [path.name], fps={'numerator': 24, 'denominator': 1})
        for name, body in (('identical', header() + header() + eight),
                           ('other size', header(2, 2) + header() + eight),
                           ('other depth', header() + header(depth=16) + sixteen),
                           ('after another chunk', header() + note + header(depth=16) + sixteen),
                           ('after the pixels', header() + eight + header())):
            with self.subTest(name):
                with patch.object(video.Image, 'open', wraps=Image.open) as opened:
                    with self.assertRaisesRegex(ValueError, 'more than one IHDR'):
                        build(signature + body + end)
                opened.assert_not_called()
        # The letters IHDR inside another chunk or after IEND are not a header.
        for name, tail in (('plain', b''), ('trailing bytes', header())):
            with self.subTest(name):
                source = build(signature + header() + note + eight + end + tail)
                self.assertEqual((source['width'], source['height']), (4, 2))
                self.assertEqual(video._image(path.read_bytes()).getpixel((3, 1)), (0x12, 0x56, 0x9a))

    def test_rgb_png_transparency_is_not_silently_discarded(self):
        path = self.root / 'transparent-rgb.png'
        Image.new('RGB', (2, 2), (10, 20, 30)).save(path, transparency=(10, 20, 30))
        with Image.open(path) as im:
            self.assertEqual(im.mode, 'RGB')
            self.assertEqual(im.convert('RGBA').getchannel('A').getextrema(), (0, 0))
        with self.assertRaisesRegex(ValueError, 'transparency'):
            video.build_source(self.root, [path.name], fps={'numerator': 24, 'denominator': 1})

    def test_cut_short_color_profile_after_pixels_is_rejected(self):
        frame = (self.root / self.paths[0]).read_bytes()
        path = self.root / 'profile.png'

        def build(profile):
            # Insert the chunk after the pixels, before the 12-byte IEND chunk.
            body = b'iCCP' + profile
            path.write_bytes(frame[:-12] + struct.pack('>I', len(profile)) + body +
                             struct.pack('>I', zlib.crc32(body)) + frame[-12:])
            return video.build_source(self.root, [path.name], fps={'numerator': 24, 'denominator': 1})
        for profile in (b'', b'name\x00'):
            with self.subTest(profile=profile):
                with self.assertRaisesRegex(ValueError, 'invalid or unsafe PNG frame'):
                    build(profile)
                with self.assertRaisesRegex(ValueError, 'invalid or unsafe PNG frame'):
                    video._image(path.read_bytes())
        # A complete chunk in the same place is still accepted, pixels unchanged.
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        build(b'name\x00\x00' + zlib.compress(profile))
        self.assertEqual(video._image(path.read_bytes()).tobytes(), video._image(frame).tobytes())

    def test_mismatched_frame_dimensions_are_rejected(self):
        Image.new('RGB', (32, 48)).save(self.root / self.paths[-1])
        with self.assertRaises(ValueError):
            video.build_source(self.root, self.paths,
                               fps={'numerator': 24, 'denominator': 1},
                               origin='synthetic')

    def test_missing_tools_are_reported_as_unavailable(self):
        with patch('silent_video.shutil.which', return_value=None):
            report = video.capabilities()
        self.assertIn('unavailable', json.dumps(report).lower())

    def test_huge_integer_fails_as_contract_error(self):
        request = deepcopy(self.request)
        request['limits']['timeout_seconds'] = 10**1000
        with self.assertRaises(ValueError):
            video.validate_request(request)

    def test_profile_schema_rejects_mixed_codec_and_container(self):
        import jsonschema
        invalid = deepcopy(video.PROFILES['h264-mp4'])
        invalid['container'] = 'webm'
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(invalid, video.schemas()['profile'])

    def test_resource_limits_reject_unbounded_or_nonfinite_values(self):
        for key, value in [('max_output_bytes', 0), ('max_log_bytes', -1),
                           ('timeout_seconds', float('inf')),
                           ('timeout_seconds', True)]:
            request = deepcopy(self.request)
            request['limits'][key] = value
            with self.subTest(key=key, value=value):
                with self.assertRaises(ValueError):
                    video.validate_request(request)


class SilentContainerGuide(unittest.TestCase):
    def test_guide_matches_active_mp4_box_guard_and_dash_prft_allowance(self):
        guide = (Path(__file__).resolve().parents[1] / 'references'
                 / 'silent-video.md').read_text(encoding='utf-8')
        normalized = ' '.join(guide.split()).lower()
        for active in (
                'mp4 walks all top-level box extents',
                f'{video.MAX_CONTAINER_BOXES} boxes',
                f'{video.MAX_CONTAINER_HEADER_BYTES // 1024} kib',
                'separate allowances cover one `moof`/`mdat` pair, one dash '
                '`styp` segment type, one `sidx` index, and one `prft` '
                'producer reference time per supported frame',
                'test_dash_with_many_producer_reference_time_boxes'):
            with self.subTest(expected=active):
                self.assertIn(active, normalized, f'missing active guide text: {active!r}')
        for obsolete in (
                'does not walk mp4 boxes',
                'impose a per-box count limit',
                'no separate `prft` or `styp` box allowance',
                'future mp4 box-counting guard'):
            with self.subTest(obsolete=obsolete):
                self.assertNotIn(obsolete, normalized, f'obsolete claim still present: {obsolete!r}')

        # Portable check of the 4,320-frame DASH prft case (> 4096 base box limit).
        frame_count = 4320
        self.assertGreater(frame_count, video.MAX_CONTAINER_BOXES)
        dash_init = mp4_box(b'ftyp', b'iso5' + b'\0' * 4 + b'iso6dash') + mp4_box(b'moov')
        fragment = mp4_box(b'prft') + mp4_box(b'moof') + mp4_box(b'mdat')
        self.assertTrue(video._mp4_header_matches(dash_init + fragment * frame_count))
        over_base_budget = mp4_box(b'free') * (video.MAX_CONTAINER_BOXES - 1)
        self.assertFalse(video._mp4_header_matches(dash_init + over_base_budget + fragment))


if __name__ == '__main__':
    unittest.main()
