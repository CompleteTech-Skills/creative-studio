import sys
import io
import json
import tempfile
import zipfile
from unittest.mock import patch
import numpy as np
from PIL import Image
import simplejpeg
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from rig_load_limits import image_dimensions, JpegWork, JPEG_IMAGE_SEGMENTS, JPEG_LOAD_SEGMENTS, LoadBudget, scan_bundle
from rig_contracts import DEFAULT_LIMITS

SEG = b'\xff\xe1\x00\x02'
FRAME = b'\xff\xc0\x00\x0b\x08\x00\x10\x00\x10\x01\x01\x11\x00'

def jpeg(n):
    return b'\xff\xd8' + SEG * n + FRAME

def real_jpeg(size=(29, 19), comments=0):
    stream = io.BytesIO()
    Image.new('RGB', size, 'red').save(stream, format='JPEG')
    raw = stream.getvalue()
    return raw[:2] + b'\xff\xfe\x00\x02' * comments + raw[2:]

class JpegWorkTests(unittest.TestCase):
    def test_image_boundary(self):
        for n in (JPEG_IMAGE_SEGMENTS - 2, JPEG_IMAGE_SEGMENTS - 1):
            self.assertEqual(image_dimensions(jpeg(n)), (16, 16))
        with self.assertRaises(RigError) as e:
            image_dimensions(jpeg(JPEG_IMAGE_SEGMENTS))
        self.assertEqual(e.exception.report['code'], 'RIG_LIMIT_JPEG_SEGMENTS')

    def test_aggregate_boundary(self):
        for total in (JPEG_LOAD_SEGMENTS - 1, JPEG_LOAD_SEGMENTS, JPEG_LOAD_SEGMENTS + 1):
            work = JpegWork()
            remaining = total
            try:
                while remaining:
                    count = min(remaining, JPEG_IMAGE_SEGMENTS)
                    image_dimensions(jpeg(count - 1), work)
                    remaining -= count
            except RigError as e:
                self.assertEqual(total, JPEG_LOAD_SEGMENTS + 1)
                self.assertEqual(e.report['code'], 'RIG_LIMIT_JPEG_SEGMENTS')
            else:
                self.assertLessEqual(total, JPEG_LOAD_SEGMENTS)

    def test_strict_header_counts_through_first_scan_only(self):
        scan = b"\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00"
        header = jpeg(1) + SEG * (JPEG_IMAGE_SEGMENTS - 3)
        work = JpegWork()
        self.assertEqual(image_dimensions(header + scan + b"data", work), (16, 16))
        self.assertEqual(work.segments, JPEG_IMAGE_SEGMENTS)
        with self.assertRaises(RigError) as caught:
            image_dimensions(header + SEG + scan)
        self.assertEqual(caught.exception.report["code"], "RIG_LIMIT_JPEG_SEGMENTS")

    def test_metadata_and_fill(self):
        icc = b'\xff\xe2\x00\x10ICC_PROFILE\x00\x01\xff'
        xmp = b'http://ns.adobe.com/xmp/extension/\x00' + b'A' * 1000
        segment = b'\xff\xe1' + (len(xmp) + 2).to_bytes(2, 'big') + xmp
        self.assertEqual(image_dimensions(b'\xff\xd8' + icc * 255 + segment * 10 + b'\xff' * 20_000_000 + FRAME[1:]), (16, 16))

    def test_bundle_shared_image_scanned_once_but_charged_per_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'geometry.zip'
            data = jpeg(100)
            with zipfile.ZipFile(path, 'w') as archive:
                archive.writestr('metadata.json', json.dumps({'images': [{'data': 'img0'}] * 3}))
                out = io.BytesIO()
                np.save(out, np.frombuffer(data, dtype='u1'))
                archive.writestr('img0.npy', out.getvalue())
            budget = LoadBudget(DEFAULT_LIMITS)
            with patch('rig_load_limits.image_dimensions', wraps=image_dimensions) as probe:
                scan_bundle(path, DEFAULT_LIMITS, budget)
            self.assertEqual(probe.call_count, 1)
            self.assertEqual(budget.texture_rgba_bytes, 3 * 16 * 16 * 4)

    def test_native_compatibility_bounds_python_walk_per_image_and_per_pass(self):
        small = real_jpeg((29, 19), comments=100)
        work_small = JpegWork(native_compatibility=True)
        self.assertEqual(image_dimensions(small, work_small), (29, 19))
        self.assertEqual(work_small.native_fallbacks, 0)
        self.assertLess(work_small.segments, JPEG_IMAGE_SEGMENTS)

        heavy = real_jpeg((29, 19), comments=JPEG_IMAGE_SEGMENTS + 200)
        work_single = JpegWork(native_compatibility=True)
        with patch.object(simplejpeg, 'decode_jpeg_header', wraps=simplejpeg.decode_jpeg_header) as header, \
                patch.object(simplejpeg, 'decode_jpeg', side_effect=AssertionError('pixels decoded')):
            self.assertEqual(image_dimensions(heavy, work_single), (29, 19))
        self.assertEqual(work_single.segments, JPEG_IMAGE_SEGMENTS)
        self.assertEqual(work_single.native_fallbacks, 1)
        self.assertEqual(header.call_count, 1)

        work_pass = JpegWork(native_compatibility=True)
        with patch.object(simplejpeg, 'decode_jpeg_header', wraps=simplejpeg.decode_jpeg_header) as header, \
                patch.object(simplejpeg, 'decode_jpeg', side_effect=AssertionError('pixels decoded')):
            for _ in range(10):
                self.assertEqual(image_dimensions(heavy, work_pass), (29, 19))
        self.assertEqual(work_pass.segments, JPEG_LOAD_SEGMENTS)
        self.assertEqual(work_pass.native_fallbacks, 10)
        self.assertEqual(header.call_count, 10)
        with self.assertRaises(RigError) as caught:
            work_pass.charge(1)
        self.assertEqual(caught.exception.report['code'], 'RIG_LIMIT_JPEG_SEGMENTS')

    def test_native_compatibility_rejects_malformed_after_threshold_and_missing_reader(self):
        base = real_jpeg((29, 19), comments=0)
        malformed_cases = (
            base[:2] + b'\xff\xfe\x00\x02' * (JPEG_IMAGE_SEGMENTS + 50) + b'GARBAGE' + base[2:],
            b'\xff\xd8' + b'\xff\xfe\x00\x02' * (JPEG_IMAGE_SEGMENTS + 50) + b'\xff\xd9',
            b'\xff\xd8' + b'\xff\xfe\x00\x02' * (JPEG_IMAGE_SEGMENTS + 50) + b'\xff',
        )
        for payload in malformed_cases:
            with self.subTest(length=len(payload)):
                with self.assertRaises(RigError) as caught:
                    image_dimensions(payload, JpegWork(native_compatibility=True))
                self.assertEqual(caught.exception.report['code'], 'RIG_TEXTURE_FORMAT')

        small = real_jpeg((29, 19), comments=100)
        heavy = real_jpeg((29, 19), comments=JPEG_IMAGE_SEGMENTS + 50)
        with patch.dict(sys.modules, {'simplejpeg': None}):
            self.assertEqual(image_dimensions(small, JpegWork(native_compatibility=True)), (29, 19))
            with self.assertRaises(RigError) as single:
                image_dimensions(heavy, JpegWork(native_compatibility=True))
            self.assertEqual(single.exception.report['code'], 'RIG_LIMIT_JPEG_SEGMENTS')
            self.assertEqual(single.exception.report['expected'], JPEG_IMAGE_SEGMENTS)
            self.assertEqual(single.exception.report['observed'], JPEG_IMAGE_SEGMENTS + 1)

            pass_work = JpegWork(native_compatibility=True)
            pass_work.segments = JPEG_LOAD_SEGMENTS
            with self.assertRaises(RigError) as aggregate:
                image_dimensions(small, pass_work)
            self.assertEqual(aggregate.exception.report['code'], 'RIG_LIMIT_JPEG_SEGMENTS')
            self.assertEqual(aggregate.exception.report['expected'], JPEG_LOAD_SEGMENTS)
            self.assertEqual(aggregate.exception.report['observed'], JPEG_LOAD_SEGMENTS + 1)
