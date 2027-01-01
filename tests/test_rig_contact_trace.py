"""Bounded frame-rate contact diagnostics use final solved FK positions."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_animation import evaluate_animation, validate_animation
from rig_errors import RigError, object_hash
from rig_skeleton import evaluate_fk
from rig_test_helpers import fixture
from rig_contact_trace import trace_contact_metrics
from rig_validation import contact_metrics


class RigContactTraceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='contact-trace-')
        self.addCleanup(temporary.cleanup)
        self.rig = fixture(temporary.name)
        self.clip = deepcopy(self.rig.clips['neutral'])
        self.clip['contacts'] = [dict(schema_version=1, id='plant', chain='arm', start=0.,
                                      end=1., target=[0., 2., 0.], kind='hand')]
        self.rig.clips = {self.clip['id']: self.clip}
        validate_animation(self.rig, self.clip)

    def test_short_contact_interval_is_traced_and_matches_independent_final_fk(self):
        # A short second plant perturbs the first chain between legacy samples.
        excursion = deepcopy(self.clip['contacts'][0])
        second = deepcopy(self.rig.manifest['controllers']['ik'][0])
        second['id'] = 'excursion-arm'
        self.rig.manifest['controllers']['ik'].append(second)
        excursion.update(id='excursion', chain='excursion-arm', start=.51, end=.52,
                         target=[.5, 2., 0.])
        validate_animation(self.rig, self.clip)
        self.clip['contacts'].append(excursion)
        legacy = np.linspace(0., 1., 7, endpoint=False)
        self.assertFalse(any(.51 <= time < .52 for time in legacy))
        baseline_clip = deepcopy(self.clip)
        baseline_clip['contacts'] = baseline_clip['contacts'][:1]
        summary = contact_metrics(self.rig, baseline_clip)
        self.assertLess(summary['contacts'][0]['max_error_m'], 1e-8)
        result = trace_contact_metrics(self.rig, self.clip, 100)
        row = result['contacts'][0]
        self.assertGreater(row['samples'], 0)
        self.assertEqual(row['id'], 'plant')
        self.assertGreater(row['max_error_m'], 1e-4)
        excursion_row = result['contacts'][1]
        self.assertGreater(excursion_row['samples'], 0)
        self.assertEqual(row['worst_frame'], round(row['worst_time'] * 100))
        # Independently calculate the reported worst residual from the final pose.
        solved = evaluate_animation(self.rig, self.clip, row['worst_time'])
        chain = self.rig.manifest['controllers']['ik'][0]
        endpoint = evaluate_fk(self.rig.skeleton, solved['pose'])[chain['bones'][-1]][:3, 3]
        np.testing.assert_allclose(row['max_error_m'], np.linalg.norm(endpoint - self.clip['contacts'][0]['target']),
                                   rtol=0, atol=1e-12)
        self.assertEqual(result['clip_id'], self.clip['id'])
        self.assertEqual(result['clip_version'], self.clip['version'])
        self.assertEqual(result['clip_content_sha256'], object_hash(self.clip))
        self.assertEqual(result['fps'], 100)
        self.assertTrue(result['unsampled_intervals'])

    def test_unreachable_goal_reports_residual_and_nonconvergence_separately(self):
        self.clip['contacts'][0]['target'] = [20., 2., 0.]
        result = trace_contact_metrics(self.rig, self.clip, 100)
        row = result['contacts'][0]
        self.assertGreater(row['max_error_m'], 1.)
        self.assertFalse(row['converged'])

    def test_coincident_contact_times_share_evaluation_and_keep_per_contact_rows(self):
        second = deepcopy(self.rig.manifest['controllers']['ik'][0])
        second['id'] = 'second-arm'
        self.rig.manifest['controllers']['ik'].append(second)
        other = deepcopy(self.clip['contacts'][0])
        other.update(id='second-plant', chain='second-arm')
        self.clip['contacts'].append(other)
        validate_animation(self.rig, self.clip)
        result = trace_contact_metrics(self.rig, self.clip, 100)
        self.assertEqual([row['id'] for row in result['contacts']], ['plant', 'second-plant'])
        self.assertGreater(result['evaluation_count'], 0)
        self.assertEqual(result['evaluation_count'], 101)
        self.assertEqual(sum(row['samples'] for row in result['contacts']), result['samples'])

    def test_terminal_contact_boundary_is_sampled_at_clip_duration(self):
        contact = self.clip['contacts'][0]
        contact['start'] = .9
        contact['end'] = self.clip['duration']
        result = trace_contact_metrics(self.rig, self.clip, 10)
        row = result['contacts'][0]
        self.assertEqual(row['samples'], 2)
        self.assertGreaterEqual(result['evaluation_count'], row['samples'])
        terminal = evaluate_animation(self.rig, self.clip, self.clip['duration'])
        self.assertIn('plant', [entry['id'] for entry in terminal['contacts']])

    def test_no_contacts_returns_empty_contact_report(self):
        self.clip['contacts'] = []
        result = trace_contact_metrics(self.rig, self.clip, 24)
        self.assertEqual(result['contacts'], [])
        self.assertEqual(result['samples'], 0)
        self.assertEqual(result['evaluation_count'], 0)
        self.assertEqual(result['unsampled_intervals'], [])

    def test_frame_work_limit_is_enforced(self):
        with self.assertRaises((RigError, ValueError)):
            trace_contact_metrics(self.rig, self.clip, 100, max_frames=1)


if __name__ == '__main__':
    unittest.main()
