"""Local immutable persistence tests for pinned Editor3D binding bundles."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import editor3d_checkpoint as checkpoint
from editor3d_contracts import contract_hash, validate_project_bundle
from rig_errors import RigError

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'examples/editor3d-contracts'


def fixture(name):
    return json.loads((FIXTURES / (name + '.json')).read_text(encoding='utf-8'))


def bundle():
    return (fixture('project'), [fixture('scene')], [fixture('node')],
            [fixture('asset')], [])


def revision_for(project, number, parent=None):
    value = fixture('revision')
    value.update(number=number, project_sha256=contract_hash(project), parent=parent)
    value['snapshot'] = dict(path='project.json', sha256='0' * 64,
                             bytes=1, media_type='application/json')
    return value


def save(root, revision, values, expected_revision, expected_sha):
    project, scenes, nodes, assets, animations = values
    return checkpoint.save_checkpoint(root, revision, project, scenes, nodes,
        assets, animations, expected_revision=expected_revision,
        expected_project_sha256=expected_sha)


class Editor3DCheckpointTests(unittest.TestCase):
    def test_populated_bundle_saves_twice_and_reopens_exact_bindings(self):
        values = bundle()
        project = values[0]
        validate_project_bundle(*values)
        with tempfile.TemporaryDirectory() as directory:
            first_revision = revision_for(project, 0)
            first = save(directory, first_revision, values, 0,
                         contract_hash(project))
            changed = deepcopy(values)
            changed[0]['revision'] = 1
            changed[0]['updated_at'] = '2026-10-25T00:00:01Z'
            second = save(directory, revision_for(changed[0], 1,
                dict(id=first_revision['id'], sha256=contract_hash(first_revision))), changed,
                0, first['project_sha256'])
            loaded = checkpoint.load_checkpoint(second['path'])
            self.assertEqual(loaded['project'], changed[0])
            self.assertEqual(loaded['scenes'], changed[1])
            self.assertEqual(loaded['nodes'], changed[2])
            self.assertEqual(loaded['assets'], changed[3])
            self.assertEqual(loaded['animations'], changed[4])
            self.assertNotEqual(first['project_sha256'], second['project_sha256'])
            self.assertNotEqual(first['manifest_sha256'], second['manifest_sha256'])

    def test_competing_writers_cannot_publish_same_revision(self):
        values = bundle(); project = values[0]
        with tempfile.TemporaryDirectory() as directory:
            revision = revision_for(project, 0)
            first = save(directory, revision, values, 0, contract_hash(project))
            with self.assertRaises(OSError):
                save(directory, revision, values, 0, contract_hash(project))
            self.assertTrue(Path(first['path']).is_dir())
            self.assertEqual(checkpoint.load_checkpoint(first['path'])['project'], project)

    def test_changed_node_fails_binding_validation_before_publication(self):
        values = bundle(); values[2][0]['native_node_id'] = 'changed-native-node'
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RigError):
                save(directory, revision_for(values[0], 0), values, 0,
                     contract_hash(values[0]))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_truncated_member_is_rejected_and_previous_checkpoint_survives(self):
        values = bundle(); project = values[0]
        with tempfile.TemporaryDirectory() as directory:
            receipt = save(directory, revision_for(project, 0), values, 0,
                           contract_hash(project))
            node_file = Path(receipt['path']) / 'nodes' / 'node.json'
            if not node_file.exists():
                node_file = Path(receipt['path']) / 'groups' / 'node.json'
            node_file.write_bytes(node_file.read_bytes()[:-3])
            with self.assertRaises(RigError):
                checkpoint.load_checkpoint(receipt['path'])
            self.assertTrue(Path(receipt['path']).exists())

    def test_injected_write_failure_leaves_no_partial_checkpoint(self):
        values = bundle(); project = values[0]
        original = Path.open
        failed = False
        def fail_once(path, *args, **kwargs):
            nonlocal failed
            if not failed and path.name == 'node.json':
                failed = True
                raise OSError('injected write failure')
            return original(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            prior_revision = revision_for(project, 0)
            prior = save(directory, prior_revision, values, 0,
                         contract_hash(project))
            changed = deepcopy(values)
            changed[0]['revision'] = 1
            changed[0]['updated_at'] = '2026-10-25T00:00:01Z'
            with patch.object(Path, 'open', fail_once):
                with self.assertRaises((RigError, OSError)):
                    save(directory, revision_for(changed[0], 1,
                        dict(id=prior_revision['id'], sha256=contract_hash(prior_revision))), changed,
                        0, contract_hash(project))
            self.assertEqual([p.name for p in Path(directory).iterdir()],
                             [Path(prior['path']).name])
            self.assertEqual(checkpoint.load_checkpoint(prior['path'])['project'], project)


if __name__ == '__main__':
    unittest.main()
