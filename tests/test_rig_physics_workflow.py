"""Keep both native acceptance suites in the shared physics job."""
from pathlib import Path
import unittest


class PhysicsWorkflowTests(unittest.TestCase):
    def test_native_job_runs_liquid_and_particle_acceptance(self):
        workflow = Path(__file__).resolve().parents[1] / '.github/workflows/physics-backends.yml'
        job = workflow.read_text(encoding='utf-8').split('\n  native-physics:\n', 1)[1]
        self.assertNotRegex(job, r'(?m)^(<<<<<<<|=======|>>>>>>>)')
        for pattern, log in (("'test_rig_physics_liquid*.py'", 'liquid'),
                             ('test_rig_physics_particles.py', 'particle')):
            with self.subTest(pattern=pattern):
                command = (f'python -B -m unittest discover -s tests -p {pattern} '
                           f'-v 2>&1 | tee physics-evidence/{log}-tests.log')
                self.assertEqual(job.splitlines().count('          ' + command), 1)
        self.assertIn('HATCH_LIQUID_EVIDENCE: physics-evidence/liquid', job)
        for kind in ('fountain', 'sparks'):
            self.assertIn(f'physics_particle_example.py physics-evidence/{kind} --kind {kind}', job)

    def test_native_job_verifies_required_liquid_evidence(self):
        workflow = Path(__file__).resolve().parents[1] / '.github/workflows/physics-backends.yml'
        job = workflow.read_text(encoding='utf-8').split('\n  native-physics:\n', 1)[1]
        self.assertIn('for case in pouring baseline viscous stationary moving uncontained; do', job)
        self.assertIn('python -B scripts/physics_liquid.py verify "physics-evidence/liquid/$case"', job)
