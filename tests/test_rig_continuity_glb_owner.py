"""Direct GLB geometry owner admission tests; fixtures are synthetic and local."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))

from continuity_capabilities import Admission, Policy
from continuity_capability_owners import pointer
from continuity_contracts import VERSION
from continuity_glb_owner import GLBOwner
from test_rig_continuity_inspection import gltf


class GLBOwnerAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'evidence').mkdir()
        (self.root / 'project.json').write_text('{"fixture":true}\n')
        self.project = pointer(self.root, self.root / 'project.json', kind='project-revision')
        # Keep process-lifetime peak independent of the order these suites ran in.
        for target in ('continuity_capabilities._peak_memory_bytes', 'continuity_glb_owner._peak_memory_bytes'):
            measured = patch(target, lambda: 64 * 1024 * 1024)
            measured.start()
            self.addCleanup(measured.stop)

    def owner(self, *, skinned=False, partial=False, expiry_seconds=300):
        path, builder = gltf(self.root, 'model.glb', skinned=skinned)
        if partial:
            builder.json['extensionsUsed'] = ['KHR_materials_ior']
            builder.json['materials'][0]['extensions'] = {'KHR_materials_ior': {'ior': 1.3}}
            builder.write(path)
        return GLBOwner(self.root, 'model.glb', 'evidence', expiry_seconds=expiry_seconds)

    def request(self, owner, *, resources=None):
        check = dict(id='inspect-glb', capability='geometry-inspection', schema_version=VERSION,
            inputs=[owner.bound], input_types=['model-gltf-binary'], output_types=['native-inspection'],
            resources=resources or dict(memory_bytes=256*1024*1024, disk_bytes=4*1024*1024,
                cpu_seconds=30, gpu_bytes=0, concurrency=1), required_fields=[], allow_fallback=True,
            gpu_required=False, needs_visual_approval=False)
        return dict(schema_version=VERSION, kind='continuity-capability-request', request_id='glb-owner-test',
            project_revision=self.project, checks=[check])

    def engine(self, owner):
        return Admission(self.root, policy=Policy(asset_rights=True,
            allowed_owners=frozenset({'hatch-rig'}), max_cpu_seconds=60), owners=[owner])

    def test_admission_inspects_static_and_skinned_glbs(self):
        for skinned in (False, True):
            with self.subTest(skinned=skinned):
                owner = self.owner(skinned=skinned)
                result = self.engine(owner).run(self.request(owner))
                row = result['checks'][0]
                self.assertIn(result['outcome'], ('partial', 'executed'))
                self.assertEqual(result['integrity'], 'verified')
                receipt = row['measurements']['inspection']
                self.assertGreater(receipt['analysis']['vertices'], 0)
                self.assertEqual(row['snapshot']['input_types'], ['model-gltf-binary'])
                self.assertEqual(row['measurements']['media_type'], 'model/gltf-binary')
                self.assertFalse(result['visual_approval'])
                if skinned:
                    self.assertTrue(receipt['skins'])

    def test_partial_material_coverage_and_unsupported_channels_are_explicit(self):
        owner = self.owner(partial=True)
        result = self.engine(owner).run(self.request(owner))
        row = result['checks'][0]
        receipt = row['measurements']['inspection']
        self.assertIn('material_coverage', receipt)
        self.assertEqual(receipt['material_coverage'], 'partial')
        self.assertIn('source_features', receipt)
        self.assertIn('animation_channels', receipt['source_features'])
        self.assertIn('source-hierarchy', row['limitations'])
        self.assertIn('extensions-and-channels', row['limitations'])
        self.assertIn('materials', row['missing_fields'])
        self.assertIn('partial-material-coverage', row['limitations'])

    def test_changed_source_bytes_fail_integrity(self):
        owner = self.owner()
        source = self.root / 'model.glb'
        source.write_bytes(source.read_bytes() + b' ')
        result = self.engine(owner).run(self.request(owner))
        self.assertEqual(result['integrity'], 'failed')
        self.assertIn('integrity', result['checks'][0]['unsatisfied_gates'])

    def test_missing_dependency_fails_during_admission(self):
        from unittest.mock import patch

        owner = self.owner()
        with patch('continuity_inspection.inspect_asset', side_effect=ValueError(
                'CONTINUITY_INSPECTION_CLOSURE: GLB has missing dependencies')):
            result = self.engine(owner).run(self.request(owner))
        self.assertEqual(result['checks'][0]['outcome'], 'failed')
        self.assertIn('canonical-reference', result['checks'][0]['unsatisfied_gates'])

    def test_expired_probe_is_not_admitted(self):
        owner = self.owner(expiry_seconds=1)
        admission = self.engine(owner)
        admission.clock = lambda: datetime.now(timezone.utc) + timedelta(seconds=3)
        result = admission.run(self.request(owner))
        self.assertEqual(result['checks'][0]['outcome'], 'blocked_missing_capability')

    def test_denied_memory_reservation_fails_closed(self):
        owner = self.owner()
        request = self.request(owner, resources=dict(memory_bytes=1, disk_bytes=4*1024*1024,
            cpu_seconds=30, gpu_bytes=0, concurrency=1))
        result = self.engine(owner).run(request)
        self.assertEqual(result['checks'][0]['outcome'], 'failed')
        self.assertIn('resource-memory_bytes', result['checks'][0]['unsatisfied_gates'])


if __name__ == '__main__':
    unittest.main()
