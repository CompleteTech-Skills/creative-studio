"""Focused offline admission coverage for operation-specific fallback."""
from contextlib import contextmanager
import shutil
import tempfile
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuity_capabilities import Admission, OwnerAdapter, Policy
from continuity_capability_owners import RigOwner, pointer
from continuity_contracts import VERSION

REPO = Path(__file__).resolve().parents[1]


class ContinuityCapabilityAdmissionTest(unittest.TestCase):
    def test_unavailable_and_supported_operations_are_order_independent(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'evidence').mkdir()
            (root / 'project.json').write_bytes(b'{"fixture":true}\n')
            project = pointer(root, root / 'project.json', kind='project-revision')
            shutil.copytree(REPO / 'examples/rig-3d/robotic', root / 'rig')
            local = RigOwner(root, 'rig/rig.json', 'evidence', 'geometry-inspection')

            class UnavailablePhysics(OwnerAdapter):
                def snapshot(self):
                    snap = local.snapshot()
                    snap.update(capability_id='physics-continuation',
                                implementation_id='physics-continuation',
                                operations=['physics-continuation'], status='unavailable',
                                backend_version=None, tested_operations=[], evidence=[])
                    return snap

                @contextmanager
                def reserve(self, check):
                    yield

                def execute(self, check):
                    raise AssertionError('unavailable operation must not execute')

            policy = Policy(allowed_owners=frozenset(['hatch-rig']), asset_rights=True,
                            max_cpu_seconds=4096, max_disk_bytes=2**32)
            engine = Admission(root, policy=policy, owners=[local, UnavailablePhysics()])

            def check(identifier, capability, inputs, input_types):
                return dict(id=identifier, capability=capability, schema_version=VERSION,
                    inputs=inputs, input_types=input_types, output_types=['native-inspection'],
                    resources=dict(memory_bytes=512*1024*1024, disk_bytes=8*1024*1024,
                                   cpu_seconds=30, gpu_bytes=0, concurrency=1),
                    required_fields=[], allow_fallback=True, gpu_required=False,
                    needs_visual_approval=False)

            unavailable = check('physics', 'physics-continuation', [], [])
            supported = check('geometry', 'geometry-inspection', [local.bound], ['hatch-3d-rig'])
            outcomes = []
            for checks in ([unavailable, supported], [supported, unavailable]):
                request = dict(schema_version=VERSION, kind='continuity-capability-request',
                    request_id='fallback-order', project_revision=project, checks=checks)
                result = engine.run(request)
                by_id = {item['id']: item for item in result['checks']}
                self.assertFalse(result['visual_approval'])
                self.assertEqual(result['integrity'], 'verified')
                self.assertEqual(by_id['physics']['outcome'], 'blocked_missing_capability')
                self.assertEqual(by_id['physics']['evidence'], [])
                self.assertIsNone(by_id['physics']['measurements'])
                self.assertEqual(by_id['geometry']['outcome'], 'partial', by_id['geometry'])
                self.assertTrue(by_id['geometry']['evidence'])
                self.assertEqual(by_id['geometry']['implementation_id'], 'independent-geometry-parser')
                evidence = by_id['geometry']['evidence']
                self.assertTrue(all(item['kind'] == 'evidence' and item['sha256']
                                    for item in evidence))
                outcomes.append({
                    'outcome': by_id['geometry']['outcome'],
                    'implementation_id': by_id['geometry']['implementation_id'],
                    'evidence': sorted(item['sha256'] for item in evidence),
                    'missing_fields': by_id['geometry']['missing_fields'],
                })
            self.assertEqual(outcomes[0], outcomes[1])


if __name__ == '__main__':
    unittest.main()
