"""Admission coverage for source-bound local image comparison."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuity_capabilities import Admission, Policy
from continuity_capability_owners import RigOwner, pointer
from continuity_contracts import VERSION
from continuity_image_comparison import VisualComparisonOwner

REPO = Path(__file__).resolve().parents[1]


class ImageComparisonAdmissionTest(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'evidence').mkdir()
        (self.root / 'project.json').write_bytes(b'{"fixture":true}\n')
        self.project = pointer(self.root, self.root / 'project.json', kind='project-revision')
        self.fixed_peak = patch('continuity_capabilities._peak_memory_bytes', lambda: 64 * 1024 * 1024)
        self.fixed_peak.start()
        self.addCleanup(self.fixed_peak.stop)
        Image.new('RGBA', (8, 8), (20, 30, 40, 255)).save(self.root / 'reference.png')
        Image.new('RGBA', (8, 8), (20, 30, 40, 255)).save(self.root / 'candidate.png')

    def request(self, owner, *, memory=256 * 1024 * 1024, threshold=0):
        return dict(schema_version=VERSION, kind='continuity-capability-request', request_id='image-comparison',
                    project_revision=self.project,
                    checks=[dict(id='compare', capability='visual-comparison', schema_version=VERSION,
                                 inputs=list(owner.bound.values()), input_types=['reference-image', 'candidate-image'],
                                 output_types=['visual-metrics'],
                                 resources=dict(memory_bytes=memory, disk_bytes=8 * 1024 * 1024,
                                                cpu_seconds=30, gpu_bytes=0, concurrency=1),
                                 required_fields=['visual-metrics'], allow_fallback=True,
                                 gpu_required=False, needs_visual_approval=False)])

    def engine(self, *owners, asset_rights=True, allowed_owners=None):
        if allowed_owners is None:
            allowed_owners = {'hatch-visual-comparison', 'hatch-rig'}
        return Admission(self.root, policy=Policy(asset_rights=asset_rights,
                         allowed_owners=frozenset(allowed_owners), max_cpu_seconds=4096,
                         max_disk_bytes=2**32), owners=owners)

    def owner(self, *, threshold=0):
        return VisualComparisonOwner(self.root, 'reference.png', 'candidate.png', 'evidence', threshold=threshold)

    def test_equal_images_report_metrics_and_keep_visual_approval_pending(self):
        owner = self.owner()
        result = self.engine(owner).run(self.request(owner))
        row = result['checks'][0]
        self.assertEqual(result['outcome'], 'needs_visual_review', result)
        metrics = row['measurements']['metrics']
        self.assertEqual(metrics['mae'], 0.0)
        self.assertEqual(metrics['rmse'], 0.0)
        self.assertEqual(metrics['ssim'], 1.0)
        self.assertEqual(metrics['max_channel_delta'], 0)
        self.assertEqual(metrics['percent_pixels_over_threshold'], 0.0)
        self.assertIn('visual-approval', row['unsatisfied_gates'])
        self.assertFalse(result['visual_approval'])

    def test_known_alpha_change_is_measured(self):
        from PIL import Image

        pixels = Image.new('RGBA', (8, 8), (20, 30, 40, 255))
        pixels.putpixel((0, 0), (20, 30, 40, 127))
        pixels.save(self.root / 'candidate.png')
        owner = self.owner()
        result = self.engine(owner).run(self.request(owner))
        metrics = result['checks'][0]['measurements']['metrics']
        self.assertAlmostEqual(metrics['mae'], 128 / (8 * 8 * 4))
        self.assertEqual(metrics['max_channel_delta'], 128)
        self.assertAlmostEqual(metrics['percent_pixels_over_threshold'], 100 / 64)
        self.assertFalse(result['visual_approval'])

    def test_mismatched_dimensions_are_rejected_during_admission(self):
        from PIL import Image

        Image.new('RGBA', (9, 8), (20, 30, 40, 255)).save(self.root / 'candidate.png')
        owner = self.owner()
        result = self.engine(owner).run(self.request(owner))
        row = result['checks'][0]
        self.assertEqual(row['outcome'], 'failed', result)
        self.assertEqual(row['measurements']['comparison_status'], 'rejected-dimension-mismatch')

    def test_changed_source_after_probe_is_not_compared(self):
        owner = self.owner()
        before = set((self.root / 'evidence').iterdir())
        (self.root / 'candidate.png').write_bytes(b'changed bytes after probe')
        result = self.engine(owner).run(self.request(owner))
        row = result['checks'][0]
        self.assertEqual(row['outcome'], 'failed', result)
        self.assertIn(row['unsatisfied_gates'][0], ('canonical-reference', 'integrity'))
        self.assertEqual(before, set((self.root / 'evidence').iterdir()))

    def test_insufficient_memory_reservation_fails_closed(self):
        owner = self.owner()
        result = self.engine(owner).run(self.request(owner, memory=1024))
        self.assertEqual(result['checks'][0]['outcome'], 'failed', result)
        self.assertIn('resource-memory_bytes', result['checks'][0]['unsatisfied_gates'])

    def test_denied_asset_rights_fail_closed(self):
        owner = self.owner()
        result = self.engine(owner, asset_rights=False).run(self.request(owner))
        self.assertEqual(result['checks'][0]['outcome'], 'failed', result)
        self.assertIn('permission', result['checks'][0]['unsatisfied_gates'])

    def test_independent_rig_check_runs_alongside_comparison(self):
        from PIL import Image

        shutil.copytree(REPO / 'examples/rig-3d/robotic', self.root / 'rig')
        image_owner = self.owner()
        rig_owner = RigOwner(self.root, 'rig/rig.json', 'evidence', 'geometry-inspection')
        request = self.request(image_owner)
        request['checks'][0]['inputs'] = [*image_owner.bound.values(), rig_owner.bound]
        independent = dict(request['checks'][0])
        independent.update(id='rig-check', capability='geometry-inspection', inputs=[rig_owner.bound],
                           input_types=['hatch-3d-rig'], output_types=['native-inspection'],
                           required_fields=[])
        request['checks'].append(independent)
        result = self.engine(image_owner, rig_owner).run(request)
        self.assertEqual(result['checks'][0]['outcome'], 'needs_visual_review', result)
        self.assertIn(result['checks'][1]['outcome'], ('partial', 'executed'), result)
        self.assertTrue(result['checks'][1]['evidence'])


if __name__ == '__main__':
    unittest.main()
