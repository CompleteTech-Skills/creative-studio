"""Read-only Director candidate assessment against real local library records."""
from copy import deepcopy
import hashlib
import json
import tempfile
from pathlib import Path
import unittest

from asset_library import AssetLibrary, file_record
from asset_library_contracts import seal
from director_asset_resolution import AssetResolver, ResolutionError


def stable(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


class DirectorAssetResolutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.payload = self.root / 'mesh.obj'
        self.payload.write_bytes(b'o triangle\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
        self.license = self.root / 'license.txt'
        self.license.write_bytes(b'CC0-1.0\n')
        files = [file_record(self.payload, 'mesh/triangle.obj', 'geometry'),
                 file_record(self.license, 'source/license.txt', 'license', False)]
        self.manifest = seal(dict(
            schema_version=1, kind='asset-library-version',
            identity=dict(id='triangle', namespace='fixtures', library='test-library',
                          slug='triangle', name='Triangle', kind='prop', subtype='mesh',
                          created_at='2026-10-23T00:00:00Z', attribution='Test author', owner='Test author'),
            version='1.0.0', files=files, dependencies=[],
            metadata=dict(description='Test geometry', category='geometry', author='Test author',
                          publisher='Test author', source_url='local:test', license='CC0-1.0',
                          allowed_uses=['test', 'render'], keywords=['triangle'], style_refs=[],
                          capabilities=['render'], review_status='unreviewed'),
            compatibility=dict(coordinate_system='right-handed-y-up-z-forward', unit_scale=1,
                               rig_signature=[], skeleton_signature=[], material_capabilities=[],
                               texture_channels=[], animation_channels=[], renderers=[], formats=['obj'],
                               extensions=[], consumer_capabilities=['render']),
            previews=[], provenance=dict(method='fixture', origin='Test fixture', fixture=True,
                sources=[files[0]], provider=[], tools=[], parents=[], edits=[],
                license_evidence=[files[1]], permissions=[], uncertainty=[]),
            publication=dict(visibility='private', distribution='not-evaluated',
                license_evaluation='evidence-retained', inventory=[f['path'] for f in files],
                verification='payload-verified', integration='not-exercised')))
        self.library = AssetLibrary(self.root / 'library', create=True)
        self.reference = self.library.register(self.manifest,
            {'mesh/triangle.obj': self.payload, 'source/license.txt': self.license})
        self.artifact = dict(artifact_id='triangle-mesh', kind='model3d-mesh', schema_version=1,
                             semantic_version='1.0.0', path='mesh/triangle.obj',
                             sha256=self.manifest['files'][0]['sha256'],
                             byte_size=self.manifest['files'][0]['bytes'], media_type='model/obj',
                             provenance_ref=None, fixture=True, dependencies=[])
        self.spec = dict(schema_version=1, kind='director-asset-spec', id='req-triangle',
            semantic_version='1.0.0', logical_id='triangle', asset_type='prop',
            semantic_role='triangle prop', visual_characteristics=[], capabilities=['render'],
            source_policy=dict(network='deny', providers=[], paid='deny', policy_ref=None),
            candidates=[self.artifact], formats=['obj'], scale_meters=1,
            coordinates=dict(handedness='right', right='+X', up='+Y', forward='+Z', unit='meter',
                angles='radian', quaternion='XYZW', matrices='column-vectors', time='second'),
            materials=[], textures=[], polygon_budget=100, memory_budget=1000000,
            licensing='CC0-1.0', attribution='Test author', dependencies=[], review='unreviewed',
            substitutions=[], generation_required=False)
        self.spec_ref = dict(artifact_id='spec-triangle', kind='director-asset-spec', schema_version=1,
            semantic_version='1.0.0', path='specs/triangle.json', sha256='1' * 64, byte_size=512,
            media_type='application/json', provenance_ref=None, fixture=True, dependencies=[])
        self.snapshot_ref = dict(artifact_id='registry-one', kind='director-asset-registry', schema_version=1,
            semantic_version='1.0.0', path='registry/assets.json', sha256='2' * 64, byte_size=256,
            media_type='application/json', provenance_ref=None, fixture=True, dependencies=[])

    def make_request(self, spec_refs=None, *, license_policy='render'):
        return dict(schema_version=1, kind='director-request', method='AssetResolver.resolve',
            context=dict(project_id='project-fixture', project_revision_sha256='0' * 64,
                request_id='asset-resolution-test', idempotency_key='asset-resolution-test', attempt_id='test',
                capability_snapshot_sha256='0' * 64, budget_reservation_id=None,
                cancellation_token='test', deadline='2030-01-01T00:00:00Z',
                policy=dict(network='deny', providers=[], paid='deny', policy_ref=None)),
            input=dict(specs=[self.spec_ref] if spec_refs is None else spec_refs,
                registry_snapshot=self.snapshot_ref, reuse_policy='reuse-compatible',
                license_policy=license_policy))

    def snapshot(self, *artifacts):
        return dict(schema_version=1, reference=deepcopy(self.snapshot_ref),
                    candidates=[dict(artifact=deepcopy(a), reference=deepcopy(self.reference))
                                for a in artifacts])

    def resolve(self, *artifacts, spec=None, license_policy='render', library=None, snapshot=None):
        document = self.spec if spec is None else spec
        request = self.make_request(license_policy=license_policy)
        return AssetResolver(library or self.library, snapshot or self.snapshot(*artifacts)).resolve(
            request, {stable(self.spec_ref): document})

    def test_real_registration_is_resolved_but_still_unreviewed_fixture(self):
        result = self.resolve(self.artifact)
        requirement = result['requirements'][0]
        self.assertEqual(requirement['disposition'], 'unreviewed')
        self.assertEqual(requirement['spec'], self.spec_ref)
        self.assertEqual(requirement['candidates'], [self.artifact])
        self.assertIn('review-required:metadata-unreviewed', requirement['reasons'])
        self.assertIn('fixture-candidate', requirement['reasons'])

    def test_shuffled_candidate_order_is_deterministic(self):
        second = dict(self.artifact, artifact_id='triangle-copy', path='mesh/other.obj')
        first = self.snapshot(self.artifact, second)
        reversed_snapshot = self.snapshot(second, self.artifact)
        a = self.resolve(self.artifact, second, snapshot=first)
        b = self.resolve(self.artifact, second, snapshot=reversed_snapshot)
        self.assertEqual(a, b)

    def test_duplicate_spec_refs_are_rejected_by_request_contract(self):
        request = self.make_request([self.spec_ref, self.spec_ref])
        with self.assertRaises(ResolutionError):
            AssetResolver(self.library, self.snapshot(self.artifact)).resolve(
                request, {stable(self.spec_ref): self.spec})

    def test_absent_candidate_is_missing(self):
        result = self.resolve()
        self.assertEqual(result['requirements'][0]['disposition'], 'missing')
        self.assertIn('no-pinned-local-candidate', result['requirements'][0]['reasons'])

    def test_prohibited_use_and_license_are_incompatible(self):
        result = self.resolve(self.artifact, license_policy='redistribute')
        self.assertEqual(result['requirements'][0]['disposition'], 'incompatible')
        self.assertIn('prohibited-use', result['requirements'][0]['reasons'])
        self.assertIn('distribution-not-cleared', result['requirements'][0]['reasons'])
        result = self.resolve(self.artifact, spec=dict(self.spec, licensing='GPL-3.0-only'))
        self.assertIn('licensing-mismatch', result['requirements'][0]['reasons'])

    def test_stale_pinned_hash_is_unavailable(self):
        snapshot = self.snapshot(self.artifact)
        snapshot['candidates'][0]['reference']['sha256'] = '0' * 64
        result = self.resolve(self.artifact, snapshot=snapshot)
        self.assertEqual(result['requirements'][0]['disposition'], 'unavailable')

    def test_stale_director_artifact_hash_is_unavailable(self):
        stale = dict(self.artifact, sha256=hashlib.sha256(b'other').hexdigest())
        result = self.resolve(stale, spec=dict(self.spec, candidates=[stale]))
        self.assertEqual(result['requirements'][0]['disposition'], 'unavailable')
        self.assertIn('candidate-artifact-mismatch', result['requirements'][0]['reasons'])

    def test_inaccessible_owner_bytes_are_unavailable(self):
        class InaccessibleLibrary:
            def resolve(self, reference):
                raise OSError('unavailable fixture bytes')

        result = self.resolve(self.artifact, library=InaccessibleLibrary())
        requirement = result['requirements'][0]
        self.assertEqual(requirement['disposition'], 'unavailable')
        self.assertIn('candidate-bytes-unavailable', requirement['reasons'])

    def test_identity_capability_and_unit_mismatches_have_stable_reasons(self):
        spec = dict(self.spec, logical_id='different-identity', capabilities=['render', 'rig'], scale_meters=2)
        result = self.resolve(self.artifact, spec=spec)
        self.assertEqual(result['requirements'][0]['disposition'], 'incompatible')
        self.assertEqual(result['requirements'][0]['reasons'],
                         ['capability-mismatch', 'identity-mismatch', 'unit-mismatch'])


if __name__ == '__main__':
    unittest.main()
