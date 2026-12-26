import sys
import io
import json
import tempfile
import zipfile
from unittest.mock import patch
import numpy as np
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

    def test_metadata_and_fill(self):
        icc = b'\xff\xe2\x00\x10ICC_PROFILE\x00\x01\xff'
        xmp = b'http://ns.adobe.com/xmp/extension/\x00' + b'A' * 1000
        segment = b'\xff\xe1' + (len(xmp) + 2).to_bytes(2, 'big') + xmp
        self.assertEqual(image_dimensions(b'\xff\xd8' + icc * 255 + segment * 10 + b'\xff' * 20_000_000 + FRAME[1:]), (16, 16))

    def test_bundle_aggregate_boundary(self):
        for total in (5, 6, 7):
            with self.subTest(total=total), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'geometry.zip'
                images = [jpeg(1), jpeg(total - 3)]
                with zipfile.ZipFile(path, 'w') as archive:
                    archive.writestr('metadata.json', json.dumps({'images': [{'data': 'img0'}, {'data': 'img1'}]}))
                    for i, data in enumerate(images):
                        out = io.BytesIO()
                        np.save(out, np.frombuffer(data, dtype='u1'))
                        archive.writestr('img%d.npy' % i, out.getvalue())
                with patch('rig_load_limits.JPEG_LOAD_SEGMENTS', 6):
                    if total <= 6:
                        scan_bundle(path, DEFAULT_LIMITS, LoadBudget(DEFAULT_LIMITS))
                    else:
                        with self.assertRaises(RigError) as error:
                            scan_bundle(path, DEFAULT_LIMITS, LoadBudget(DEFAULT_LIMITS))
                        self.assertEqual(error.exception.report['code'], 'RIG_LIMIT_JPEG_SEGMENTS')
