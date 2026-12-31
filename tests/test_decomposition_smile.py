"""Opt-in smile proposals stay source-bound and use face-local detections."""
from __future__ import annotations

import copy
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
from character_decomposition import create_decomposition


class SmileProposalTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.root = self.home / 'run'
        source = self.home / 'source.png'
        Image.new('RGB', (80, 60), '#aabbcc').save(source)
        create_decomposition(source, self.root, background='keep', fixture=True,
                             origin='Synthetic smile detector contract fixture')
        self.model, self.captured = self._model()

    def _model(self, smile=True):
        files = [
            {'name': name, 'sha256': (str(i + 1) * 64)}
            for i, name in enumerate(analysis.MODEL_FILES)
        ]
        if smile:
            files.append({'name': 'haarcascade_smile.xml', 'sha256': '3' * 64})
        return ({'provider': 'local-opencv',
                 'name': 'opencv-haar-face-eye-mouth' if smile else 'opencv-haar-face-eye',
                 'version': 'fixture', 'files': files,
                 'identity_evidence': 'fixture exact bytes'},
                {item['name']: item['name'].encode() for item in files})

    def _prepare(self, taxonomy=None):
        taxonomy = taxonomy or ['face/region', 'face/mouth-region']
        with mock.patch.object(analysis, '_capture_model', return_value=(self.model, self.captured)):
            return analysis.prepare(self.root, 'opencv-haar', enabled=True, taxonomy=taxonomy)

    def test_smile_taxonomy_is_opt_in_and_default_identity_stays_two_models(self):
        legacy, _ = self._model(smile=False)
        with mock.patch.object(analysis, '_capture_model', return_value=(legacy, {})):
            job = analysis.prepare(self.root, 'opencv-haar', enabled=True)
        self.assertEqual(job['request']['taxonomy'], ['face/region', 'face/eye-region'])
        self.assertEqual(len(job['request']['model']['files']), 2)
        self.assertNotIn('mouth', job['request']['model']['name'])
        job = self._prepare()
        self.assertIn('face/mouth-region', job['request']['taxonomy'])
        self.assertEqual(job['request']['model'], self.model)

    def test_smile_capture_requires_installed_bytes_only_when_opted_in(self):
        import os
        with tempfile.TemporaryDirectory() as temp:
            models = Path(temp)
            for name in analysis.MODEL_FILES:
                (models / name).write_bytes(b'<cascade/>')
            class FakeClassifier:
                def read(self, node): return True
            fake_cv2 = types.SimpleNamespace(
                FileStorage=lambda *args: None, CascadeClassifier=FakeClassifier,
                FILE_STORAGE_READ=0, FILE_STORAGE_MEMORY=4,
                data=types.SimpleNamespace(haarcascades=str(models) + os.sep),
                __version__='fixture')
            with mock.patch.dict(sys.modules, {'cv2': fake_cv2}):
                captured_model, _ = analysis._capture_model()
                self.assertEqual(len(captured_model['files']), 2)
                with self.assertRaisesRegex(ValueError, 'smile|cascade|regular'):
                    analysis._capture_model(include_smile=True)

    def test_worker_rejects_model_bytes_changed_after_prepare(self):
        job = self._prepare()
        changed = copy.deepcopy(self.model)
        changed['files'][-1]['sha256'] = 'f' * 64
        with mock.patch.dict(sys.modules, {'cv2': None}), \
             mock.patch.object(analysis, '_capture_model', return_value=(changed, self.captured)):
            with self.assertRaisesRegex(ValueError, 'identity changed'):
                analysis._worker(self.root, job['job'])

    def _run_fake_worker(self, taxonomy, smile_boxes):
        job = self._prepare(taxonomy)
        class Detector:
            def __init__(self, kind): self.kind = kind
            def detectMultiScale(self, image, **kwargs):
                if self.kind == 'face': return [(10, 12, 40, 36)]
                if self.kind == 'eye': return []
                return smile_boxes
        fake_cv2 = types.SimpleNamespace(
            COLOR_RGB2GRAY=1, setNumThreads=lambda count: None,
            cvtColor=lambda image, mode: image)
        class FakeArray:
            def __getitem__(self, key): return self
        fake_numpy = types.SimpleNamespace(asarray=lambda image: FakeArray())
        def classifier(_cv2, payload, name):
            return Detector('face' if 'frontalface' in name else
                            'eye' if 'eye' in name else 'smile')
        loaded = []
        def recording_classifier(module, payload, name):
            loaded.append(name)
            return classifier(module, payload, name)
        with mock.patch.dict(sys.modules, {'cv2': fake_cv2, 'numpy': fake_numpy}), \
             mock.patch.object(analysis, '_capture_model', return_value=(self.model, self.captured)), \
             mock.patch.object(analysis, '_classifier_from_xml', side_effect=recording_classifier), \
             mock.patch.object(analysis, '_source_image', return_value=Image.new('RGB', (80, 60))):
            analysis._worker(self.root, job['job'])
        folder = self.root / 'analysis-jobs' / job['job']
        return json.loads((folder / 'worker-response.json').read_text()), loaded

    def test_smile_detection_is_offset_from_face_crop_and_parented_when_requested(self):
        response, _ = self._run_fake_worker(['face/region', 'face/mouth-region'], [(4, 7, 12, 5)])
        mouths = [part for part in response['annotation']['components']
                  if part['category'] == 'face/mouth-region']
        self.assertEqual(len(mouths), 1)
        self.assertEqual(mouths[0]['parent_id'], 'face-region-1')
        self.assertEqual(mouths[0]['mask']['polygons'][0][0], [14, 19])
        self.assertTrue(any('coarse' in note.lower() for note in mouths[0]['notes']))

    def test_no_smile_detections_do_not_infer_mouth_from_face_shape(self):
        response, _ = self._run_fake_worker(['face/region', 'face/mouth-region'], [])
        self.assertEqual(response['status'], 'proposed')
        self.assertFalse(any(part['category'] == 'face/mouth-region'
                             for part in response['annotation']['components']))

    def test_smile_can_be_requested_without_face_proposal_parent(self):
        response, _ = self._run_fake_worker(['face/mouth-region'], [(2, 3, 8, 4)])
        mouths = [part for part in response['annotation']['components']
                  if part['category'] == 'face/mouth-region']
        self.assertEqual(len(mouths), 1)
        self.assertIsNone(mouths[0]['parent_id'])

    def test_face_only_taxonomy_does_not_load_smile_classifier(self):
        _response, loaded = self._run_fake_worker(['face/region'], [(2, 3, 8, 4)])
        self.assertNotIn('haarcascade_smile.xml', loaded)
