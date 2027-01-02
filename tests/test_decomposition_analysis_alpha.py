"""Pillow fixtures for local detector input and extraction. No cascades run."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import decomposition_analysis as analysis
from character_decomposition import create_decomposition, load_decomposition, recompose


class AnalysisAlphaTests(unittest.TestCase):
    def detect(self, image, faces, eyes=(), mouths=()):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        home = Path(temporary.name)
        source, root = home / 'art.png', home / 'run'
        image.save(source)
        original = source.read_bytes()
        digest = hashlib.sha256(original).hexdigest()
        create_decomposition(source, root, background='keep', fixture=True,
                             origin='Synthetic alpha test with stub detections')

        # Capture the Pillow pixels at the RGB-to-gray boundary. The stub
        # classifiers only need a sliceable stand-in for the grayscale image.
        gray = mock.MagicMock()
        cv2 = types.SimpleNamespace(setNumThreads=mock.Mock(), COLOR_RGB2GRAY=1,
                                    cvtColor=mock.Mock(return_value=gray))
        numpy = types.SimpleNamespace(asarray=lambda image: image)
        files = (*analysis.MODEL_FILES, analysis.SMILE_MODEL_FILE)
        captured = {name: name.encode() for name in files}
        model = {'provider': 'local-opencv', 'name': 'opencv-haar-face-eye-mouth',
                 'version': 'fixture', 'identity_evidence': 'Stub classifiers only',
                 'files': [{'name': name, 'sha256': hashlib.sha256(data).hexdigest()}
                           for name, data in captured.items()]}
        detectors = [mock.Mock(detectMultiScale=mock.Mock(return_value=boxes))
                     for boxes in (faces, eyes, mouths)]
        with mock.patch.dict(sys.modules, {'cv2': cv2, 'numpy': numpy}), \
             mock.patch.object(analysis, '_capture_model', return_value=(model, captured)), \
             mock.patch.object(analysis, '_classifier_from_xml', side_effect=detectors):
            job = analysis.prepare(root, 'opencv-haar', enabled=True,
                                   taxonomy=['face/region', 'face/eye-region', 'face/mouth-region'])
            analysis._worker(root, job['job'])
        pixels, mode = cv2.cvtColor.call_args.args
        self.assertEqual(mode, cv2.COLOR_RGB2GRAY)
        self.assertEqual(pixels.mode, 'RGB')
        self.assertEqual(pixels.size, image.size)
        receipt = root / 'analysis-jobs' / job['job'] / 'worker-response.json'
        response = json.loads(receipt.read_text(encoding='utf-8'))
        self.assertEqual(response['model'], model)
        self.assertEqual(response['request_sha256'], job['job'])
        self.assertEqual(response['source_sha256'], digest)
        self.assertEqual(response['annotation']['source_sha256'], digest)
        analysis.ingest(root, job['job'], receipt)
        return pixels, response, root, original

    def test_hidden_rgb_changes_only_source_identity_and_edges_survive_extraction(self):
        results = []
        for hidden in [(255, 0, 0, 0), (0, 255, 255, 0)]:
            art = Image.new('RGBA', (64, 32), hidden)
            art.paste((9, 48, 177, 255), (48, 8, 60, 24))
            art.putpixel((47, 8), (255, 0, 64, 128))
            pixels, response, root, original = self.detect(
                art, [(0, 0, 32, 32), (32, 0, 32, 32)],
                eyes=[(0, 8, 8, 8), (8, 8, 8, 8)], mouths=[(0, 20, 12, 6)])
            results.append((pixels, response))
            self.assertEqual(pixels.getpixel((0, 0)), (128, 128, 128))
            self.assertEqual(pixels.getpixel((47, 8)), (192, 64, 96))
            self.assertEqual(pixels.getpixel((48, 8)), (9, 48, 177))
            face, eye = response['annotation']['components']
            self.assertEqual([face['category'], eye['category']], ['face/region', 'face/eye-region'])
            self.assertEqual(eye['parent_id'], face['id'])
            analysis.apply(root, response['request_sha256'])
            manifest = load_decomposition(root)
            self.assertEqual((root / manifest['source']['path']).read_bytes(), original)
            self.assertEqual(manifest['review']['status'], 'pending')
            self.assertFalse(manifest['extensions']['decomposition_analysis']['semantic_approval'])
            for part in manifest['components']:
                self.assertEqual(part['review']['status'], 'pending')
                self.assertEqual(part['provenance']['source_sha256'], response['source_sha256'])
            expected = Image.new('RGBA', art.size)
            expected.paste(art, mask=art.getchannel('A').point(lambda a: 255 if a else 0))
            self.assertEqual(recompose(root, manifest).tobytes(), expected.tobytes())
        (first, a), (second, b) = results
        self.assertEqual(first.tobytes(), second.tobytes())
        self.assertEqual(a['annotation']['components'], b['annotation']['components'])
        self.assertNotEqual(a['source_sha256'], b['source_sha256'])

    def test_opaque_rgb_is_unchanged(self):
        art = Image.new('RGB', (48, 32), (10, 20, 30))
        art.putpixel((0, 3), (255, 1, 0))
        pixels, _, _, _ = self.detect(art, [(0, 0, 32, 32)])
        self.assertEqual(pixels.tobytes(), art.tobytes())

    def test_only_empty_detections_are_unsupported(self):
        art = Image.new('RGBA', (64, 32), (255, 240, 30, 0))
        art.putpixel((32, 0), (10, 20, 30, 255))
        _, response, _, _ = self.detect(art, [(0, 0, 32, 32)])
        self.assertEqual(response['status'], 'unsupported')
        self.assertEqual(response['annotation']['components'], [])

    def test_child_owning_all_visible_pixels_has_no_missing_parent(self):
        art = Image.new('RGBA', (32, 32))
        art.putpixel((10, 10), (7, 8, 9, 1))
        _, response, root, _ = self.detect(art, [(0, 0, 32, 32)], eyes=[(8, 8, 8, 8)])
        eye, = response['annotation']['components']
        self.assertEqual(eye['category'], 'face/eye-region')
        self.assertIsNone(eye['parent_id'])
        analysis.apply(root, response['request_sha256'])
        self.assertEqual(recompose(root).getpixel((10, 10)), (7, 8, 9, 1))
