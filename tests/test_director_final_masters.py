"""Offline source readiness for the Director's final 720 frame masters."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import director_contracts as dc
import director_final_masters as final_masters

FPS = {'numerator': 24, 'denominator': 1}
RESOLUTION = [1280, 720]
CONTRACTS = json.loads((ROOT / 'examples/director-contracts/contracts.json').read_text())
PLAN = json.loads((ROOT / 'examples/director-contracts/shot-plan-fixture.json').read_text())


def png_bytes():
    output = io.BytesIO()
    Image.new('RGB', tuple(RESOLUTION), (37, 91, 143)).save(output, format='PNG')
    return output.getvalue()


class DirectorFinalMastersTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoded = png_bytes()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.paths = []

    def tearDown(self):
        self.temp.cleanup()

    def make_plan(self, ranges=None):
        plan = deepcopy(PLAN)
        ranges = ranges or [(0, 360), (360, 720)]
        plan['shots'] = [deepcopy(PLAN['shots'][0]) for _ in ranges]
        for i, (shot, (start, end)) in enumerate(zip(plan['shots'], ranges)):
            shot.update(id=f'shot-{i}', start_frame=start, end_frame=end,
                        duration_frames=end-start)
        return plan

    def make_pairs(self, ranges=None):
        """Write 720 real PNG masters while reusing the encoded fixture bytes."""
        ranges = ranges or [(0, 360), (360, 720)]
        self.paths = []
        for index in range(720):
            relative = f'frames/frame-{index:04d}.png'
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.encoded)
            self.paths.append(relative)
        req_template = deepcopy(next(x for x in CONTRACTS if x.get('kind') == 'director-request'
                                     and x.get('method') == 'RenderAdapter.verify'))
        result_template = deepcopy(next(x for x in CONTRACTS if x.get('kind') == 'director-result'
                                        and x.get('method') == 'RenderAdapter.verify'))
        pairs = []
        segments = [(start, min(start + 180, end))
                    for shot_start, shot_end in ranges
                    for start in range(shot_start, shot_end, 180)
                    for end in [shot_end]]
        for start, end in segments:
            end = min(start + 180, end)
            request = deepcopy(req_template)
            result = deepcopy(result_template)
            request['input']['frame_range'] = {'start_frame': start, 'end_frame': end}
            request['input']['frame_rate'] = deepcopy(FPS)
            request['input']['resolution'] = deepcopy(RESOLUTION)
            request['context']['request_id'] = f'verify-{start}-{end}'
            result['operation_id'] = request['context']['request_id']
            value = result['value']
            value['frame_range'] = {'start_frame': start, 'end_frame': end}
            value['frame_rate'] = deepcopy(FPS)
            value['resolution'] = deepcopy(RESOLUTION)
            value['scene_snapshot'] = deepcopy(request['input']['scene_snapshot'])
            value['frames'] = []
            request['input']['frames'] = []
            for index in range(start, end):
                name = self.paths[index]
                ref = {'artifact_id': f'frame-{index}', 'kind': 'png-frame',
                       'schema_version': 1, 'semantic_version': '1.0.0',
                       'path': name, 'sha256': hashlib.sha256(self.encoded).hexdigest(),
                       'byte_size': len(self.encoded), 'media_type': 'image/png',
                       'provenance_ref': None, 'fixture': True, 'dependencies': []}
                request['input']['frames'].append(deepcopy(ref))
                value['frames'].append({'index': index,
                    'timestamp': {'numerator': index, 'denominator': 24},
                    'resolution': deepcopy(RESOLUTION), 'artifact': deepcopy(ref),
                    'decode_evidence': deepcopy(ref), 'dependency_snapshot': deepcopy(ref)})
            result['input_digest'] = dc.object_hash(request)
            pairs.append({'request': request, 'result': result})
        return pairs

    def test_valid_cut_returns_ordered_inventory_and_per_shot_ranges(self):
        report = final_masters.inspect_final_masters(self.root, self.make_plan(), self.make_pairs())
        self.assertTrue(report['ready'])
        self.assertEqual(len(report['source']['frames']), 720)
        self.assertEqual(report['source']['fps'], FPS)
        self.assertEqual((report['source']['width'], report['source']['height']), tuple(RESOLUTION))
        self.assertEqual([(x['start_frame'], x['end_frame']) for x in report['shots']],
                         [(0, 360), (360, 720)])

    def test_repeated_or_missing_cut_boundary_frame_is_rejected(self):
        pairs = self.make_pairs()
        pairs[2]['result']['value']['frames'][0]['index'] = 359
        with self.assertRaisesRegex(ValueError, 'global frame 360'):
            final_masters.inspect_final_masters(self.root, self.make_plan(), pairs)
        pairs = self.make_pairs()
        pairs[2]['result']['value']['frames'].pop(0)
        with self.assertRaisesRegex(ValueError, 'global frame 360'):
            final_masters.inspect_final_masters(self.root, self.make_plan(), pairs)

    def test_changed_pinned_bytes_and_corrupt_png_are_rejected(self):
        pairs = self.make_pairs()
        (self.root / self.paths[360]).write_bytes(self.encoded + b'changed')
        with self.assertRaises(ValueError):
            final_masters.inspect_final_masters(self.root, self.make_plan(), pairs)
        pairs = self.make_pairs()
        (self.root / self.paths[360]).write_bytes(b'not a PNG')
        with self.assertRaises(ValueError):
            final_masters.inspect_final_masters(self.root, self.make_plan(), pairs)

    def test_wrong_render_rate_is_rejected(self):
        pairs = self.make_pairs()
        pairs[2]['result']['value']['frame_rate'] = {'numerator': 25, 'denominator': 1}
        with self.assertRaises(ValueError):
            final_masters.inspect_final_masters(self.root, self.make_plan(), pairs)


if __name__ == '__main__':
    unittest.main()
