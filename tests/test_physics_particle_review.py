"""Offline diagnostic track views for verified particle snapshots."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import physics_backends as core
from physics_particles import ParticleBackend
from physics_backend_example import build_inputs
import physics_particle_review as review


def bake(root, *, empty=False):
    world, payloads = build_inputs(frames=25)
    world['bodies'] = [world['bodies'][1]]
    world['solver'].update(backend='particles-native', required_categories=['particles', 'rigid-body'])
    world['components'] = [dict(id='ball', category='particles', geometry='ball-asset', count=8,
        lifetime_seconds=.04, seed=91, mass=1., radius=.05, initial_velocity=[0., 2., 0.], colliders=[])]
    world['budgets']['particles'] = 8
    settings = dict(schema_version=1, kind='hatch-physics-particle-settings',
        world_sha256=core.digest(core.canonical(world)), emitters=[dict(component='ball', shape='point',
        rate=dict(numerator=0 if empty else 12, denominator=1), burst=0 if empty else 1,
        start=dict(numerator=0, denominator=1), end=dict(numerator=1, denominator=2), spread=0.,
        drag=0., restitution=.5, collision='none')])
    backend = ParticleBackend()
    prepared = backend.prepare(world, settings, payloads)
    try:
        backend.bake(backend.simulate(prepared), root)
    finally:
        backend.cleanup(prepared)
    return root


class ParticleReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = bake(self.root / 'cache')

    def test_track_points_and_counts_match_detached_samples(self):
        samples = review.read_samples(self.cache, start_frame=0, end_frame=4)
        dest = self.root / 'tracks.svg'
        review.main(['review', str(self.cache), str(dest), '--start-frame', '0', '--end-frame', '4', '--color-by', 'speed'])
        xml = ET.parse(dest).getroot()
        circles = [item for item in xml.iter() if item.tag.endswith('circle')]
        expected = [(sample['frame'], particle['id'], particle['position'])
                    for sample in samples['samples'] for particle in sample['particles']]
        self.assertEqual(len(circles), len(expected))
        actual = {(int(c.get('data-frame')), c.get('data-particle-id')) for c in circles}
        self.assertEqual(actual, {(frame, particle_id) for frame, particle_id, _ in expected})
        for circle in circles:
            frame = int(circle.get('data-frame'))
            particle_id = circle.get('data-particle-id')
            particle = next(p for sample in samples['samples'] if sample['frame'] == frame
                            for p in sample['particles'] if p['id'] == particle_id)
            self.assertEqual([float(v) for v in circle.get('data-world-position').split(',')], particle['position'])
        self.assertEqual(samples['live_counts'], [len(s['particles']) for s in samples['samples']])
        labels = ''.join(xml.itertext())
        self.assertIn('replay', labels.lower())
        self.assertIn(str(samples['fixture']), labels)
        self.assertIn('unreviewed', labels.lower())
        self.assertIn('speed', labels.lower())
        self.assertIn('s · live', labels)
        self.assertIn('speed (units/s):', labels)

    def test_bounded_read_keeps_verify_fields_and_inclusive_frames(self):
        verified = review.read_samples(self.cache, start_frame=2, end_frame=4)
        self.assertEqual(verified['status'], 'hash-and-state-verified')
        self.assertEqual([s['frame'] for s in verified['samples']], [2, 3, 4])
        self.assertEqual(verified['sample_count'], 25)

    def test_empty_particle_frames_are_rendered_with_zero_counts(self):
        empty_cache = bake(self.root / 'empty-cache', empty=True)
        result = review.read_samples(empty_cache, start_frame=0, end_frame=3)
        self.assertEqual(result['live_counts'], [0, 0, 0, 0])
        dest = self.root / 'empty.svg'
        review.main(['review', str(empty_cache), str(dest), '--start-frame', '0', '--end-frame', '3'])
        self.assertTrue(dest.is_file())
        self.assertEqual(len([e for e in ET.parse(dest).getroot().iter() if e.tag.endswith('circle')]), 0)

    def test_corrupt_cache_is_rejected(self):
        payload = self.cache / 'particles.json'
        payload.write_bytes(payload.read_bytes() + b' ')
        with self.assertRaises(core.BackendError):
            review.read_samples(self.cache)

    def test_output_point_bound_and_occupied_destination(self):
        dest = self.root / 'too-many.svg'
        with patch('sys.stderr'):
            self.assertEqual(review.main(['review', str(self.cache), str(dest), '--max-points', '1']), 2)
        self.assertFalse(dest.exists())
        dest.write_text('keep')
        with patch('sys.stderr'):
            self.assertEqual(review.main(['review', str(self.cache), str(dest)]), 2)
        self.assertEqual(dest.read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
