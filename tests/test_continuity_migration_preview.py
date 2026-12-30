"""Focused tests for read-only selected continuity migration previews."""
from copy import deepcopy
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuity_registry import IdentityRegistry
from continuity_contracts import digest
from continuity_test_helpers import pointer, sample, write_assets, review_for


class MigrationPreviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.assets = self.root / 'assets'
        write_assets(self.assets)
        self.registry = IdentityRegistry(self.root / 'identity.sqlite', asset_root=self.assets)
        self.registry.create_identity(sample('identity'))

    def tearDown(self):
        self.registry.close()
        self.temp.cleanup()

    def promote(self, version, parent=None):
        revision = sample('revision')
        revision.update(revision_id=f'robot-r{version}', semantic_version=f'{version}.0.0',
                        parent_revision_id=parent)
        revision['visual_spec']['description'] = f'Preview metadata revision {version}'
        checksum = self.registry.create_draft(f'draft{version}', revision)
        self.registry.promote(f'draft{version}', expected_sha256=checksum,
                              review=review_for(self.assets, revision, name=f'review{version}'))
        return revision, checksum

    def register_repeated_instances(self, first_hash):
        pin = dict(identity_id='robot', revision_id='robot-r1', semantic_version='1.0.0',
                   sha256=first_hash)
        bindings = dict(schema_version='1.0.0', project_id='project', project_revision=pointer(),
                        instances=[dict(instance_id=name, entity_id=f'entity-{name}', shot_id='shot',
                                        revision=deepcopy(pin)) for name in ('a', 'b', 'c')])
        return bindings, self.registry.register_bindings(bindings)

    def test_preview_is_read_only_and_matches_commit_for_one_repeated_instance(self):
        _, first_hash = self.promote(1)
        _, target_hash = self.promote(2, 'robot-r1')
        original, starting_hash = self.register_repeated_instances(first_hash)
        before_db = list(self.registry.db.iterdump())
        preview = self.registry.preview_migrate_selected('project', ['b'], 'robot-r2',
                                                        expected_sha256=starting_hash)
        self.assertEqual(list(self.registry.db.iterdump()), before_db)
        self.assertEqual(self.registry.bindings('project')['document'], original)
        self.assertEqual(preview['starting_sha256'], starting_hash)
        self.assertEqual(preview['target_pin'], dict(identity_id='robot', revision_id='robot-r2',
                         semantic_version='2.0.0', sha256=target_hash))
        self.assertEqual(preview['unchanged_instance_ids'], ['a', 'c'])
        self.assertEqual(preview['instances'], [
            dict(instance_id='b', before=original['instances'][1]['revision'],
                 after=preview['target_pin'])
        ])
        proposed = deepcopy(original)
        proposed['instances'][1]['revision'] = preview['target_pin']
        self.assertEqual(preview['proposed_bindings_sha256'], digest(proposed))
        committed_hash = self.registry.migrate_selected('project', ['b'], 'robot-r2',
                                                        expected_sha256=starting_hash)
        self.assertEqual(committed_hash, preview['proposed_bindings_sha256'])
        self.assertEqual(self.registry.bindings('project')['document'], proposed)

    def test_intervening_update_makes_preview_digest_stale(self):
        _, first_hash = self.promote(1)
        self.promote(2, 'robot-r1')
        _, starting_hash = self.register_repeated_instances(first_hash)
        preview = self.registry.preview_migrate_selected('project', ['a'], 'robot-r2',
                                                        expected_sha256=starting_hash)
        self.registry.migrate_selected('project', ['c'], 'robot-r2', expected_sha256=starting_hash)
        current = list(self.registry.db.iterdump())
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.registry.migrate_selected('project', ['a'], 'robot-r2',
                                           expected_sha256=preview['starting_sha256'])
        self.assertEqual(list(self.registry.db.iterdump()), current)

    def test_preview_rejects_deprecated_target_changed_payload_wrong_identity_and_duplicates(self):
        _, first_hash = self.promote(1)
        self.promote(2, 'robot-r1')
        _, starting_hash = self.register_repeated_instances(first_hash)
        with self.assertRaisesRegex(ValueError, 'DEPRECATED'):
            self.registry.deprecate('robot-r2', expected_sha256=self.registry.revision('robot-r2')['sha256'],
                                    reason='No longer approved for new bindings')
            self.registry.preview_migrate_selected('project', ['a'], 'robot-r2', expected_sha256=starting_hash)
        self.promote(3, 'robot-r2')
        changed = sample('revision')
        changed.update(revision_id='robot-r4', semantic_version='4.0.0', parent_revision_id='robot-r3')
        changed['components'][0]['local_transform']['translation'] = [1, 0, 0]
        checksum = self.registry.create_draft('draft4', changed)
        self.registry.promote('draft4', expected_sha256=checksum,
                              review=review_for(self.assets, changed, name='review4'))
        with self.assertRaisesRegex(ValueError, 'ADAPTER_REQUIRED'):
            self.registry.preview_migrate_selected('project', ['a'], 'robot-r4', expected_sha256=starting_hash)
        other = sample('identity')
        other.update(identity_id='other', display_name='Other fixture')
        self.registry.create_identity(other)
        foreign = sample('revision')
        foreign.update(identity_id='other', revision_id='other-r1', semantic_version='1.0.0')
        foreign_hash = self.registry.create_draft('foreign', foreign)
        self.registry.promote('foreign', expected_sha256=foreign_hash,
                              review=review_for(self.assets, foreign, name='foreign-review'))
        with self.assertRaisesRegex(ValueError, 'IDENTITY'):
            self.registry.preview_migrate_selected('project', ['a'], 'other-r1', expected_sha256=starting_hash)
        with self.assertRaisesRegex(ValueError, 'SELECTION'):
            self.registry.preview_migrate_selected('project', ['a', 'a'], 'robot-r3',
                                                  expected_sha256=starting_hash)


if __name__ == '__main__':
    unittest.main()
