"""Bounded, stable read-only pages over continuity registry history."""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from unittest.mock import patch

from continuity_registry import IdentityRegistry
from continuity_test_helpers import pointer, review_for, sample, write_assets

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'continuity_history.py'
PYTHON = sys.executable


class ContinuityHistoryPageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.assets = self.root / 'assets'
        write_assets(self.assets)
        self.path = self.root / 'registry.sqlite'
        self.registry = IdentityRegistry(self.path, asset_root=self.assets)

    def tearDown(self):
        self.registry.close()
        self.temp.cleanup()

    def add_identity(self, identity_id):
        identity = sample('identity')
        identity['identity_id'] = identity_id
        self.registry.create_identity(identity)

    def promote(self, identity_id='robot', version=1, parent=None, *, select=False):
        identity = sample('identity')
        identity['identity_id'] = identity_id
        if not self.registry.db.execute('SELECT 1 FROM identities WHERE id=?', (identity_id,)).fetchone():
            self.registry.create_identity(identity)
        revision = sample('revision')
        revision.update(identity_id=identity_id, revision_id=f'{identity_id}-r{version}',
                        semantic_version=f'{version}.0.0', parent_revision_id=parent)
        revision['visual_spec']['description'] = f'Synthetic revision {version}'
        draft_hash = self.registry.create_draft(f'{identity_id}-draft{version}', revision)
        review = review_for(self.assets, revision, name=f'{identity_id}-review{version}')
        self.registry.promote(f'{identity_id}-draft{version}', expected_sha256=draft_hash,
                              review=review, select=select)
        return revision, draft_hash

    def test_pages_are_bounded_and_cursor_walks_fixed_snapshot(self):
        self.add_identity('robot')
        self.add_identity('bird')
        expected = self.registry.history()
        self.assertEqual([item['subject'] for item in expected], ['robot', 'bird'])

        first = self.registry.history_page(limit=1)
        self.assertEqual(first['items'], expected[:1])
        self.assertEqual(first['high_water_mark'], expected[-1]['sequence'])
        self.assertTrue(first['has_more'])
        self.assertIsInstance(first['next_cursor'], str)
        self.assertNotEqual(first['next_cursor'], '')

        # Another registry handle appends after the high-water mark has been set.
        with IdentityRegistry(self.path, asset_root=self.assets) as writer:
            identity = sample('identity')
            identity['identity_id'] = 'fox'
            writer.create_identity(identity)

        second = self.registry.history_page(limit=1, cursor=first['next_cursor'])
        self.assertEqual(second['items'], expected[1:])
        self.assertEqual(second['high_water_mark'], first['high_water_mark'])
        self.assertFalse(second['has_more'])
        self.assertIsNone(second['next_cursor'])

    def test_page_query_unpacks_only_returned_records_and_reads_do_not_change_history(self):
        for identifier in ('robot', 'bird', 'fox', 'cat'):
            self.add_identity(identifier)
        before = self.registry.history()
        original_unpack = __import__('continuity_registry')._unpack
        with patch('continuity_registry._unpack', wraps=original_unpack) as unpack:
            page = self.registry.history_page(limit=2)
        self.assertEqual(len(page['items']), 2)
        self.assertEqual(unpack.call_count, 2)
        self.assertEqual(self.registry.history(), before)

    def test_invalid_page_arguments_are_rejected_without_mutating_history(self):
        self.add_identity('robot')
        before = self.registry.history()
        for limit in (0, -1, True, 1000000):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.registry.history_page(limit=limit)
        with self.assertRaises(ValueError):
            self.registry.history_page(limit=1, cursor='not-a-cursor')
        self.assertEqual(self.registry.history(), before)

    def test_cli_requires_existing_registry_and_returns_structured_error_without_creation(self):
        missing = self.root / 'missing.sqlite'
        result = subprocess.run(
            [PYTHON, str(SCRIPT), '--registry', str(missing), '--asset-root', str(self.assets),
             'history'], capture_output=True, text=True,
            env={**os.environ, 'PYTHONPATH': str(ROOT / 'scripts')})
        self.assertEqual(result.returncode, 2)
        error = json.loads(result.stdout)
        self.assertEqual(set(error), {'code', 'error'})
        self.assertFalse(missing.exists())

    def test_cli_rejects_unknown_identity_with_json_error(self):
        result = subprocess.run(
            [PYTHON, str(SCRIPT), '--registry', str(self.path), '--asset-root', str(self.assets),
             'identity', 'missing'], capture_output=True, text=True,
            env={**os.environ, 'PYTHONPATH': str(ROOT / 'scripts')})
        self.assertEqual(result.returncode, 2)
        self.assertEqual(set(json.loads(result.stdout)), {'code', 'error'})
        self.assertEqual(result.stderr, '')

    def test_cli_history_returns_cursor_for_next_page(self):
        self.add_identity('robot')
        self.add_identity('bird')
        command = [PYTHON, str(SCRIPT), '--registry', str(self.path),
                   '--asset-root', str(self.assets), 'history', '--limit', '1']
        env = {**os.environ, 'PYTHONPATH': str(ROOT / 'scripts')}
        first_run = subprocess.run(command, capture_output=True, text=True, env=env)
        self.assertEqual(first_run.returncode, 0, first_run.stderr)
        first = json.loads(first_run.stdout)
        self.assertEqual(len(first['items']), 1)
        self.assertTrue(first['has_more'])
        self.assertIsInstance(first['next_cursor'], str)
        second_run = subprocess.run(command + ['--cursor', first['next_cursor']],
                                    capture_output=True, text=True, env=env)
        self.assertEqual(second_run.returncode, 0, second_run.stderr)
        second = json.loads(second_run.stdout)
        self.assertEqual(len(second['items']), 1)
        self.assertFalse(second['has_more'])
        self.assertIsNone(second['next_cursor'])
        self.assertEqual(first['high_water_mark'], second['high_water_mark'])

    def test_cli_compare_reports_field_changes_without_geometry_review(self):
        self.promote()
        second = sample('revision')
        second.update(revision_id='robot-r2', semantic_version='2.0.0', parent_revision_id='robot-r1')
        second['visual_spec']['description'] = 'Changed description'
        draft_hash = self.registry.create_draft('robot-draft2', second)
        self.registry.promote('robot-draft2', expected_sha256=draft_hash,
                              review=review_for(self.assets, second, name='robot-review2'))
        result = subprocess.run(
            [PYTHON, str(SCRIPT), '--registry', str(self.path), '--asset-root', str(self.assets),
             'compare', 'robot-r1', 'robot-r2'], capture_output=True, text=True,
            env={**os.environ, 'PYTHONPATH': str(ROOT / 'scripts')})
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value['change_kind'], 'field_changes')
        self.assertEqual(value['geometric_inspection'], 'not_performed')
        self.assertTrue(any(item['path'].endswith('/description') for item in value['changes']))
        self.assertFalse(value['geometry_compared'])
        self.assertFalse(value['visual_approval'])

    def test_instance_migration_changes_only_selected_instance_pin(self):
        _, robot_old = self.promote('robot', select=True)
        _, bird_hash = self.promote('bird', select=True)
        self.promote('robot', version=2, parent='robot-r1')
        robot_pin = dict(identity_id='robot', revision_id='robot-r1',
                         semantic_version='1.0.0', sha256=robot_old)
        bird_pin = dict(identity_id='bird', revision_id='bird-r1',
                        semantic_version='1.0.0', sha256=bird_hash)
        bindings = dict(schema_version='1.0.0', project_id='migration-project',
                        project_revision=pointer(), instances=[
            dict(instance_id='hero', entity_id='robot-entity', shot_id='shot', revision=robot_pin),
            dict(instance_id='bird', entity_id='bird-entity', shot_id='shot', revision=bird_pin)])
        before_hash = self.registry.register_bindings(bindings)
        history_before = self.registry.history()
        after_hash = self.registry.migrate_selected('migration-project', ['hero'], 'robot-r2',
                                                    expected_sha256=before_hash)
        after = self.registry.bindings('migration-project')
        self.assertNotEqual(after_hash, before_hash)
        self.assertEqual(after['document']['instances'][0]['revision']['revision_id'], 'robot-r2')
        self.assertEqual(after['document']['instances'][1], bindings['instances'][1])
        migration = [item for item in self.registry.history()[len(history_before):]
                     if item['action'] == 'migrate-selected']
        self.assertEqual(len(migration), 1)
        self.assertEqual(migration[0]['subject'], 'migration-project')
        self.assertEqual(migration[0]['details']['before_sha256'], before_hash)
        self.assertEqual(migration[0]['details']['after_sha256'], after_hash)

    def test_cli_project_shows_exact_instance_pins_selection_and_deprecation(self):
        _, old_hash = self.promote(select=True)
        _, new_hash = self.promote(version=2, parent='robot-r1')
        pin = dict(identity_id='robot', revision_id='robot-r1', semantic_version='1.0.0', sha256=old_hash)
        bindings = dict(schema_version='1.0.0', project_id='project', project_revision=pointer(), instances=[
            dict(instance_id='hero', entity_id='entity-1', shot_id='shot-1', revision=deepcopy(pin))])
        self.registry.register_bindings(bindings)
        self.registry.deprecate('robot-r1', expected_sha256=old_hash, reason='Superseded in this fixture')
        before = self.registry.history()
        result = subprocess.run(
            [PYTHON, str(SCRIPT), '--registry', str(self.path), '--asset-root', str(self.assets),
             'project', 'project'], capture_output=True, text=True,
            env={**os.environ, 'PYTHONPATH': str(ROOT / 'scripts')})
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value['instances'][0]['revision_id'], 'robot-r1')
        self.assertEqual(value['instances'][0]['sha256'], old_hash)
        self.assertNotEqual(value['instances'][0]['sha256'], new_hash)
        self.assertTrue(value['instances'][0]['selected'])
        self.assertTrue(value['instances'][0]['deprecated'])
        self.assertFalse(value['geometry_inspected'])
        self.assertFalse(value['visual_approval'])
        self.assertEqual(self.registry.history(), before)

    def test_compare_reports_field_changes_without_claiming_geometry_and_rejects_changed_refs(self):
        first, first_hash = self.promote()
        second = deepcopy(first)
        second.update(revision_id='robot-r2', semantic_version='2.0.0', parent_revision_id='robot-r1')
        second['visual_spec']['description'] = 'Changed description'
        second_hash = self.registry.create_draft('robot-draft2', second)
        review = review_for(self.assets, second, name='robot-review2')
        self.registry.promote('robot-draft2', expected_sha256=second_hash, review=review)
        result = self.registry.compare('robot-r1', 'robot-r2')
        self.assertEqual(result['before_sha256'], first_hash)
        self.assertEqual(result['after_sha256'], second_hash)
        self.assertTrue(any(change['path'].endswith('/description') for change in result['changes']))
        self.assertFalse(result['geometry_compared'])
        self.assertFalse(result['visual_approval'])
        before = self.registry.history()
        (self.assets / 'reference.ppm').write_bytes(b'changed reference bytes')
        with self.assertRaises(ValueError):
            self.registry.compare('robot-r1', 'robot-r2')
        self.assertEqual(self.registry.history(), before)


if __name__ == '__main__':
    unittest.main()
