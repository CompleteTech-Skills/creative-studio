"""Synthetic regression for project-scoped continuity revision migration."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuity_contracts import VERSION, canonical_bytes, digest
from continuity_registry import IdentityRegistry
from continuity_test_helpers import pointer, review_for, sample, write_assets


class ProjectPinIsolationTests(unittest.TestCase):
    def assert_project_state(self, registry, assets, bindings, payloads):
        for project_id, document in bindings.items():
            with self.subTest(project_id=project_id):
                self.assertEqual(
                    registry.bindings(project_id),
                    dict(document=document, sha256=digest(document)),
                )
                project_path = assets / document['project_revision']['path']
                self.assertEqual(project_path.read_bytes(), payloads[project_id])

    def test_migration_preserves_independent_project_with_shared_instance_and_entity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets = root / 'assets'
            write_assets(assets)
            registry_path = root / 'identity.sqlite'

            initial = sample('revision')
            metadata_update = deepcopy(initial)
            metadata_update.update(
                revision_id='robot-r2', semantic_version='1.0.1',
                parent_revision_id=initial['revision_id'],
            )
            metadata_update['visual_spec']['description'] = 'Updated synthetic fixture metadata.'

            pins = {}
            bindings = {}
            payloads = {}
            with IdentityRegistry(registry_path, asset_root=assets) as registry:
                registry.create_identity(sample('identity'))
                for revision in (initial, metadata_update):
                    revision_id = revision['revision_id']
                    draft_id = 'draft-' + revision_id
                    checksum = registry.create_draft(draft_id, revision)
                    review = review_for(assets, revision, name='review-' + revision_id)
                    registry.promote(draft_id, expected_sha256=checksum, review=review)
                    pins[revision_id] = dict(
                        identity_id=revision['identity_id'], revision_id=revision_id,
                        semantic_version=revision['semantic_version'], sha256=digest(revision),
                    )

                shared_instance = dict(instance_id='robot-instance', entity_id='robot-entity', shot_id='shot')
                for project_id in ('project-first', 'project-independent'):
                    project_path = project_id + '.json'
                    payload = canonical_bytes(dict(project_id=project_id, instances=[shared_instance]))
                    (assets / project_path).write_bytes(payload)
                    payloads[project_id] = payload
                    document = dict(
                        schema_version=VERSION, project_id=project_id,
                        project_revision=pointer(project_path, payload, kind='scene', identity=project_id),
                        instances=[dict(shared_instance, revision=pins[initial['revision_id']])],
                    )
                    bindings[project_id] = document
                    self.assertEqual(registry.register_bindings(document), digest(document))

                self.assert_project_state(registry, assets, bindings, payloads)
                project_id = 'project-first'
                instance_ids = [shared_instance['instance_id']]
                target_revision_id = metadata_update['revision_id']
                original_hash = digest(bindings[project_id])
                migrated = deepcopy(bindings[project_id])
                migrated['instances'][0]['revision'] = pins[target_revision_id]
                self.assertEqual(
                    registry.migrate_selected(project_id, instance_ids, target_revision_id,
                                              expected_sha256=original_hash),
                    digest(migrated),
                )
                bindings[project_id] = migrated

            with IdentityRegistry(registry_path, asset_root=assets) as registry:
                self.assert_project_state(registry, assets, bindings, payloads)
                history = registry.history()
                with self.assertRaisesRegex(ValueError, '^CONTINUITY_CONFLICT: stale selected-version migration$'):
                    registry.migrate_selected(project_id, instance_ids, target_revision_id,
                                              expected_sha256=original_hash)
                self.assertEqual(registry.history(), history)
                self.assert_project_state(registry, assets, bindings, payloads)


if __name__ == '__main__':
    unittest.main()
