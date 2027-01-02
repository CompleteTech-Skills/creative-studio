import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from continuity_snapshot_inspect import inspect_snapshot


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pin(path, data, kind='revision'):
    return {'id': Path(path).stem, 'version': '1.0.0', 'path': path,
            'sha256': sha(data), 'kind': kind}


class ContinuitySnapshotInspectTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.root = self.base / 'project'
        self.root.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def write(self, relative, content):
        data = content if isinstance(content, bytes) else json.dumps(content).encode()
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return data

    def snapshot(self, refs, *, unavailable=None):
        project_revision_data = b'project-revision-v1'
        self.write('docs/project-revision.json', project_revision_data)
        project_data = self.write('docs/project.json', {
            'schema_version': '1.0.0', 'kind': 'continuity-narrative-state',
            'query': {'project_revision': pin('docs/project-revision.json', project_revision_data, 'project'),
                      'world_id': 'world', 'timeline_id': 'timeline', 'branch_id': 'main',
                      'story_time': {'numerator': 0, 'denominator': 1},
                      'presentation_time': {'numerator': 0, 'denominator': 1}, 'boundary': 'after'},
            'facts': [], 'completed_events': [], 'source_events': []})
        evaluator_data = b'evaluator-pin-v1'
        self.write('engine/evaluator.bin', evaluator_data)
        snapshot = {'schema_version': '1.0.0', 'kind': 'continuity-snapshot',
                    'snapshot_id': 'saved',
                    'query': {'project_revision': pin('docs/project.json', project_data,
                                                      'narrative-state'),
                              'world_id': 'world', 'timeline_id': 'timeline', 'branch_id': 'main',
                              'story_time': {'numerator': 0, 'denominator': 1},
                              'presentation_time': {'numerator': 0, 'denominator': 1}, 'boundary': 'after'},
                    'entities': refs, 'environment': None, 'narrative': None,
                    'dependencies': refs, 'evaluator': pin('engine/evaluator.bin', evaluator_data, 'evaluator'),
                    'unavailable_fields': unavailable or ['contact_state']}
        encoded = json.dumps(snapshot, indent=2).encode()
        self.write('snapshot.json', encoded)
        return 'snapshot.json', encoded

    def test_relocated_snapshot_follows_nested_shared_dependency_and_detects_change(self):
        leaf = self.write('payload/native.blend', b'opaque-native-payload')
        nested_doc = {'schema_version': '1.0.0', 'kind': 'continuity-revision',
                      'identity_id': 'robot', 'revision_id': 'r1', 'semantic_version': '1.0.0',
                      'parent_revision_id': None, 'asset': pin('payload/native.blend', leaf, 'mesh'),
                      'geometry': pin('payload/native.blend', leaf, 'mesh'),
                      'components': [{'id': 'root', 'parent_id': None,
                                      'local_transform': {'translation': [0, 0, 0],
                                                          'rotation': [0, 0, 0, 1],
                                                          'scale': [1, 1, 1]},
                                      'mesh': pin('payload/native.blend', leaf, 'mesh'),
                                      'materials': []}],
                      'materials': [], 'textures': [], 'rig': None,
                      'skin_weights': [], 'morphs': [], 'attachments': [],
                      'coordinates': {'handedness': 'right', 'up': '+Y', 'forward': '+Z', 'unit': 'meter',
                                      'quaternion': 'XYZW', 'angles': 'radian'},
                      'rest_pose': None, 'bounds': None,
                      'geometry_statistics': {'status': 'unverified', 'vertices': None, 'triangles': None,
                                              'components': None, 'measured_by': None},
                      'source_provenance': {'origin': 'procedural-fixture', 'fixture': True,
                                            'attribution': 'fixture', 'license': 'fixture',
                                            'created_at': '2026-10-24T00:00:00Z', 'native_receipts': []},
                      'created_at': '2026-10-24T00:00:00Z',
                      'dependencies': [], 'reference_renders': [], 'review_records': [],
                      'visual_spec': {'description': 'fixture', 'constraints': [],
                                      'approved_variations': [], 'default_pose': None,
                                      'default_expressions': []}}
        nested_bytes = self.write('docs/revision.json', nested_doc)
        other_doc = dict(nested_doc, revision_id='r2')
        other_bytes = self.write('docs/revision-2.json', other_doc)
        first, second = pin('docs/revision.json', nested_bytes), pin('docs/revision-2.json', other_bytes)
        snapshot_path, original = self.snapshot([first, second])
        first_result = inspect_snapshot(self.root, snapshot_path)
        self.assertEqual(first_result['status'], 'verified')
        self.assertFalse(first_result['replayed_state'])
        self.assertIn('contact_state', first_result['unavailable_fields'])
        self.assertEqual(first_result['counts']['documents'], 3)
        self.assertEqual(first_result['counts']['unique_dependencies'], 6)

        relocated = self.base / 'relocated'
        shutil.move(str(self.root), relocated)
        self.root = relocated
        snapshot_path = 'snapshot.json'
        self.assertEqual((relocated / snapshot_path).read_bytes(), original)
        self.assertEqual(inspect_snapshot(relocated, snapshot_path)['status'], 'verified')

        (relocated / 'payload/native.blend').unlink()
        missing = inspect_snapshot(relocated, snapshot_path)
        self.assertEqual(missing['status'], 'incomplete')
        self.assertTrue(any(item['status'] == 'missing' and 'docs/revision.json' in item['chain']
                            for item in missing['findings']))
        self.assertEqual((relocated / snapshot_path).read_bytes(), original)
        self.assertEqual((relocated / 'docs/revision.json').read_bytes(), nested_bytes)
        self.assertEqual((relocated / 'docs/revision-2.json').read_bytes(), other_bytes)
        self.write('payload/native.blend', b'changed-native-payload')
        changed = inspect_snapshot(relocated, snapshot_path)
        self.assertTrue(any(item['status'] == 'changed' for item in changed['findings']))
        self.assertEqual((relocated / snapshot_path).read_bytes(), original)
        self.assertEqual((relocated / 'docs/revision.json').read_bytes(), nested_bytes)
        self.assertEqual((relocated / 'docs/revision-2.json').read_bytes(), other_bytes)
        self.write('payload/native.blend', leaf)
        self.assertEqual(inspect_snapshot(relocated, snapshot_path)['status'], 'verified')

    def test_invalid_recognized_document_and_conflicting_bindings_are_reported(self):
        target = self.write('payload.bin', b'payload')
        invalid_bytes = self.write('docs/bad.json', {'schema_version': '1.0.0',
                                                      'kind': 'continuity-revision', 'unexpected': True})
        contradictory = pin('docs/bad.json', invalid_bytes)
        contradictory['id'] = 'another-record'
        refs = [pin('docs/bad.json', invalid_bytes), contradictory, pin('payload.bin', target)]
        path, _ = self.snapshot(refs)
        result = inspect_snapshot(self.root, path)
        self.assertIn('invalid_document', {item['status'] for item in result['findings']})
        self.assertTrue(result['conflicts'])

    def test_pinned_bindings_document_follows_project_revision_reference(self):
        bindings = {
            'schema_version': '1.0.0',
            'project_id': 'sample-project',
            'project_revision': pin('docs/project-revision-9.json', b'absent', 'project'),
            'instances': [],
        }
        bindings_bytes = self.write('bindings/many.json', bindings)
        path, _ = self.snapshot([pin('bindings/many.json', bindings_bytes, 'bindings')])

        result = inspect_snapshot(self.root, path)

        self.assertEqual(result['status'], 'incomplete')
        self.assertTrue(any(item['status'] == 'missing' and
                            item['chain'][-1] == 'docs/project-revision-9.json'
                            for item in result['findings']))
        self.assertEqual(result['counts']['documents'], 2)

    def test_each_resource_limit_returns_explicit_partial_result(self):
        target = self.write('docs/record.json', {'schema_version': '1.0.0',
                                                  'kind': 'continuity-revision', 'unexpected': True})
        ref = pin('docs/record.json', target)
        path, _ = self.snapshot([ref])
        for limits in ({'max_reads': 1}, {'max_depth': 0}, {'max_documents': 1}):
            with self.subTest(limits=limits):
                result = inspect_snapshot(self.root, path, **limits)
                self.assertIn(result['status'], ('limited', 'incomplete'))
                self.assertTrue(result['findings'])


if __name__ == '__main__':
    unittest.main()
