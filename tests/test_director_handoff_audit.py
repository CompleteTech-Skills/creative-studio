from copy import deepcopy
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from director_handoff_audit import audit_handoff
from rig_animation import clip_from_poses
from rig_skeleton import neutral_pose
from rig_test_helpers import fixture


class DirectorHandoffAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.rigs = {actor: fixture(self.temp.name, name=actor) for actor in ('giver', 'receiver')}
        for rig in self.rigs.values():
            rig.manifest['attachments'] = [dict(schema_version=1, id='hand', bone=rig.skeleton['root'],
                                                transform=self._trs())]
            poses = []
            for x in (0., .1, .2, .3):
                pose = neutral_pose(rig.skeleton)
                pose['bones'][rig.skeleton['root']] = {'translation': [x, 0., 0.]}
                poses.append(pose)
            rig.clips['handoff-walk'] = clip_from_poses(rig, 'handoff-walk', [0., 1., 2., 3.], poses, fps=1)
        self.spec = self._spec()

    @staticmethod
    def _trs(x=0.):
        return dict(translation=[x, 0., 0.], rotation=[0., 0., 0., 1.], scale=[1., 1., 1.])

    @staticmethod
    def _identity(rig):
        return dict(id=rig.manifest['id'], version=rig.manifest['version'],
                    skeleton_version=rig.skeleton['version'])

    def _spec(self):
        actors = {}
        for actor, rig in self.rigs.items():
            actors[actor] = dict(id=actor, rig_id=rig.manifest['id'], rig_version=rig.manifest['version'],
                skeleton_version=rig.skeleton['version'], clip_id='handoff-walk', placement=self._trs(),
                socket_id='hand', grip_offset=self._trs(), required_frames=[[0, 3]])
        return dict(frame_range=dict(start=0, end=3), fps=dict(numerator=1, denominator=1), transfer_frame=2,
            tolerance_m=.01, actors=actors,
            prop_samples=[dict(frame=i, transform=self._trs(x)) for i, x in enumerate((0., .1, .2, .3))],
            ownership=[dict(frame=i, owners=['giver'] if i < 2 else ['receiver']) for i in range(4)],
            expected_rig_identities={actor: self._identity(rig) for actor, rig in self.rigs.items()})

    def test_two_moving_rigs_transfer_with_contact_and_one_authority(self):
        report = audit_handoff(self.spec, self.rigs)
        self.assertTrue(report['ok'], report)
        self.assertEqual(report['samples_checked'], 4)
        self.assertTrue(all(row['contact'] for row in report['contacts']))
        self.assertIsNone(report['first_issue'])

    def test_one_frame_contact_miss_is_reported_at_that_frame(self):
        spec = deepcopy(self.spec)
        spec['prop_samples'][1]['transform'] = self._trs(.5)
        report = audit_handoff(spec, self.rigs)
        self.assertFalse(report['ok'])
        missed = [row for row in report['contacts'] if not row['contact']]
        self.assertEqual(missed[0]['frame'], 1)
        self.assertEqual(report['first_issue']['frame'], 1)
        self.assertIn('distance_m', report['first_issue'])

    def test_wrong_grip_offset_is_not_treated_as_contact(self):
        spec = deepcopy(self.spec)
        spec['actors']['receiver']['grip_offset'] = self._trs(.25)
        report = audit_handoff(spec, self.rigs)
        missed = [row for row in report['contacts'] if row['actor'] == 'receiver' and not row['contact']]
        self.assertEqual(missed[0]['frame'], 0)
        self.assertGreater(missed[0]['distance_m'], spec['tolerance_m'])

    def test_touching_does_not_grant_prop_ownership(self):
        report = audit_handoff(self.spec, self.rigs)
        at_transfer = [row for row in report['contacts'] if row['frame'] == 2]
        self.assertEqual({row['actor'] for row in at_transfer}, {'giver', 'receiver'})
        self.assertTrue(all(row['contact'] for row in at_transfer))
        self.assertEqual(self.spec['ownership'][2]['owners'], ['receiver'])

    def test_identity_change_mid_shot_is_rejected(self):
        spec = deepcopy(self.spec)
        changed = deepcopy(spec['expected_rig_identities']['giver'])
        changed['version'] = '9.9.9'
        spec['actors']['giver']['identity_samples'] = {2: changed}
        report = audit_handoff(spec, self.rigs)
        self.assertFalse(report['ok'])
        self.assertEqual(report['first_issue']['kind'], 'identity')
        self.assertEqual(report['first_issue']['frame'], 2)

    def test_incomplete_coverage_and_sample_budget_are_rejected(self):
        spec = deepcopy(self.spec)
        spec['prop_samples'].pop(1)
        report = audit_handoff(spec, self.rigs)
        self.assertFalse(report['ok'])
        self.assertEqual(report['first_issue']['kind'], 'coverage')
        self.assertEqual(report['first_issue']['frame'], 1)
        with self.assertRaises(Exception):
            audit_handoff(self.spec, self.rigs, max_samples=3)

    def test_double_owner_and_world_discontinuity_report_actor_frame_and_meters(self):
        spec = deepcopy(self.spec)
        spec['ownership'][2]['owners'] = ['giver', 'receiver']
        spec['prop_samples'][3]['transform'] = self._trs(2.)
        spec['max_discontinuity_m'] = .5
        report = audit_handoff(spec, self.rigs)
        double = next(issue for issue in report['issues'] if issue['kind'] == 'double_owner')
        discontinuity = next(issue for issue in report['issues'] if issue['kind'] == 'discontinuity')
        self.assertEqual((double['frame'], set(double['actors']), double['units']), (2, {'giver', 'receiver'}, 'meters'))
        self.assertEqual((discontinuity['frame'], discontinuity['actor'], discontinuity['units']), (3, 'receiver', 'meters'))
        self.assertGreater(discontinuity['distance_m'], .5)


if __name__ == '__main__':
    unittest.main()
