"""Explicit optional real-model execution; does not assert semantic approval."""
import json
import os
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
import decomposition_foreground as fg
from asset_contracts import sha
ROOT=Path(__file__).resolve().parents[2]
ASTRONAUT_SHA256 = '88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5'
PENNFUDAN_SOURCE_SHA256 = '130e9f9121b88ab69105f1685ce17625e97d0ef590adb9b9f076f62fc08b3343'
PENNFUDAN_TRUTH_SHA256 = '21ce5211d6745a43c0d1a31d2574810bb592971e1207b0b4a0b22e350daa6671'
PENNFUDAN_EVIDENCE = 'penn-fudan-measurements.json'

def workspace(name):
    retained=os.environ.get('HATCH_FOREGROUND_EVIDENCE_DIRECTORY')
    if retained:
        path=Path(retained)/name;path.mkdir(parents=True,exist_ok=False)
        return nullcontext(str(path))
    return tempfile.TemporaryDirectory()

@unittest.skipUnless(os.environ.get('HATCH_FOREGROUND_BACKEND_TEST')=='1', 'optional real CPU instance model')
class RealForegroundBackend(unittest.TestCase):
    def test_reader_categories_match_pinned_weights(self):
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
        self.assertEqual(fg.COCO_CATEGORIES, MaskRCNN_ResNet50_FPN_Weights.COCO_V1.meta['categories'])

    def test_real_astronaut_foreground_and_source_fidelity(self):
        source = ROOT / 'examples/decomposition/analysis/astronaut.png'
        before = sha(source)
        self.assertEqual(before, ASTRONAUT_SHA256)
        with workspace('astronaut-test') as tmp:
            root=Path(tmp)
            receipt=fg.propose(source,root/'proposals',weights=os.environ['HATCH_FOREGROUND_WEIGHTS'],
                enabled=True,origin='NASA public domain astronaut photograph',max_seconds=120)
            self.assertEqual(receipt['source']['asset']['sha256'], before)
            self.assertEqual(receipt['backend']['execution'],'local')
            self.assertFalse(receipt['anatomy_recognized'])
            self.assertEqual(receipt['review_status'],'pending')
            people=[c for c in receipt['candidates'] if c['category']=='person']
            self.assertEqual(len(people),1)
            self.assertGreater(people[0]['confidence'],.9)
            self.assertGreater(people[0]['pixels'],10000)
            run=fg.select(root/'proposals',[people[0]['id']],root/'selected')
            self.assertEqual(run['validation']['reconstruction_error']['max_channel_error'],0)
            self.assertFalse(run['analysis']['semantic_model_called'])
            self.assertEqual(sha(source),before)
            self.assertEqual(run['review']['status'],'pending')

    def test_real_two_people_masks_against_retained_ground_truth(self):
        data=os.environ.get('HATCH_FOREGROUND_PENNFUDAN')
        if not data:self.skipTest('set HATCH_FOREGROUND_PENNFUDAN to explicit dataset fixture directory')
        data=Path(data);source=data/'FudanPed00001.png';truth_path=data/'FudanPed00001_mask.png'
        self.assertEqual(sha(source), PENNFUDAN_SOURCE_SHA256)
        self.assertEqual(sha(truth_path), PENNFUDAN_TRUTH_SHA256)
        # The source, ground truth and all image-bearing runs stay in temporary storage.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            receipt=fg.propose(source,root/'proposals',weights=os.environ['HATCH_FOREGROUND_WEIGHTS'],
                enabled=True,origin='Penn-Fudan FudanPed00001; dataset ground truth used only after inference')
            self.assertEqual(receipt['source']['asset']['sha256'], PENNFUDAN_SOURCE_SHA256)
            people=[c for c in receipt['candidates'] if c['category']=='person']
            self.assertEqual(len(people),2)
            with Image.open(truth_path) as im: truth=im.convert('L')
            matches = {}
            for label in (1,2):
                target=truth.point(lambda value:255 if value==label else 0)
                ious=[]
                for person in people:
                    mask=fg._mask(root/'proposals',person['mask'],truth.size)
                    ious.append(fg.count(fg.intersect(target,mask))/fg.count(fg.union(target,mask)))
                match = max(range(len(ious)), key=ious.__getitem__)
                self.assertGreater(ious[match], .75)
                matches[match] = (label, ious[match])
            self.assertEqual(len(matches), 2)
            measurements = []
            for index,person in enumerate(people):
                run=fg.select(root/'proposals',[person['id']],root/f'person-{index}')
                self.assertTrue(run['validation']['faithful_fidelity_passed'])
                self.assertEqual(run['validation']['semantic_status'],'pending')
                label, iou = matches[index]
                measurements.append({
                    'candidate_id': person['id'], 'ground_truth_label': label, 'iou': iou,
                    'confidence': person['confidence'], 'pixels': person['pixels'],
                    'candidate_mask_sha256': person['mask']['sha256'],
                    'selected_mask_sha256': run['foreground']['mask']['sha256'],
                    'max_channel_error': run['validation']['reconstruction_error']['max_channel_error'],
                })
            evidence = {
                'fixture': 'Penn-Fudan FudanPed00001',
                'source_sha256': PENNFUDAN_SOURCE_SHA256,
                'ground_truth_sha256': PENNFUDAN_TRUTH_SHA256,
                'model_sha256': receipt['backend']['weights_sha256'],
                'proposal_receipt_sha256': sha(root / 'proposals' / fg.RECEIPT_NAME),
                'elapsed_seconds': receipt['elapsed_seconds'],
                'people': measurements,
            }
        retained = os.environ.get('HATCH_FOREGROUND_EVIDENCE_DIRECTORY')
        if retained:
            public = Path(retained)
            public.mkdir(parents=True, exist_ok=True)
            fg.atomic_json(public / PENNFUDAN_EVIDENCE, evidence)


class ForegroundEvidenceContracts(unittest.TestCase):
    def test_astronaut_evaluation_rejects_substituted_photo_before_inference(self):
        relative = Path('examples/decomposition/analysis/astronaut.png')
        self.assertEqual(sha(ROOT / relative), ASTRONAUT_SHA256)
        self.assertIn(ASTRONAUT_SHA256, (ROOT / relative.with_name('README.md')).read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / relative
            source.parent.mkdir(parents=True)
            Image.new('RGB', (16, 16), 'white').save(source)
            with patch.dict(os.environ, {'HATCH_FOREGROUND_WEIGHTS': 'unused'}), \
                 patch(f'{__name__}.ROOT', root), patch.object(fg, 'propose') as propose:
                with self.assertRaisesRegex(AssertionError, ASTRONAUT_SHA256):
                    RealForegroundBackend().test_real_astronaut_foreground_and_source_fidelity()
                propose.assert_not_called()

    def test_workflow_uploads_only_the_penn_fudan_measurement_file(self):
        workflow = (ROOT / '.github/workflows/decomposition-foreground.yml').read_text(encoding='utf-8')
        self.assertEqual(workflow.count('uses: actions/upload-artifact@'), 1)
        upload = workflow.split('uses: actions/upload-artifact@')[1]
        paths = upload.split('path: |\n')[1].split('          if-no-files-found:')[0].split()
        self.assertCountEqual(paths, [
            'foreground-evidence/astronaut-test/proposals/',
            'foreground-evidence/astronaut-test/selected/',
            f'foreground-evidence/{PENNFUDAN_EVIDENCE}',
        ])

if __name__=='__main__':unittest.main()
