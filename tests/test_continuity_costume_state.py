"""Synthetic boundary tests for persistent costume state; no visual approval."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuity_contracts import VERSION, canonical_bytes, digest
from continuity_registry import IdentityRegistry
from continuity_test_helpers import pointer, sample
from continuity_costume_state import advance_costume_state, resolve_state


class CostumeStateBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.write_bytes('project.bin', b'project revision bytes')
        (self.root / 'shot-a').mkdir()
        (self.root / 'shot-b').mkdir()
        self.write_bytes('shot-a/body.bin', b'body bytes')
        self.write_bytes('shot-b/body.bin', b'body bytes')
        self.write_bytes('shot-a/coat.bin', b'coat bytes')
        self.write_bytes('shot-b/coat.bin', b'coat bytes')
        self.write_bytes('shot-a/hat.bin', b'hat bytes')
        self.write_bytes('shot-b/hat.bin', b'hat bytes')
        self.base = self.costume('coat', 'shot-a/coat.bin', 'approved', ['shot-a/hat.bin'])
        self.alt = self.costume('blue-coat', 'shot-b/coat.bin', 'approved', [])
        self.save_doc('coat.json', self.base)
        self.save_doc('blue-coat.json', self.alt)
        self.base_ref = self.doc_ref('coat.json', self.base, 'costume', 'coat')
        self.alt_ref = self.doc_ref('blue-coat.json', self.alt, 'costume', 'blue-coat')
        self.identity = sample('identity')
        self.identity.update(identity_id='milo', approval_status='unreviewed',
                             approved_costumes=[self.base_ref, self.alt_ref])
        self.save_doc('identity.json', self.identity)
        self.identity_ref = self.doc_ref('identity.json', self.identity, 'identity', 'milo')
        self.previous = self.state('shot-a', 'a', self.base_ref, 0)
        self.following = self.state('shot-b', 'b', self.base_ref, 1)

    def tearDown(self):
        self.temp.cleanup()

    def write_bytes(self, relative, payload):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    def save_doc(self, relative, doc):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(canonical_bytes(doc))

    def doc_ref(self, path, doc, kind, ident):
        payload = canonical_bytes(doc)
        return dict(id=ident, version='1.0.0', path=path,
                    sha256=hashlib.sha256(payload).hexdigest(), kind=kind)

    def asset_ref(self, path, ident, kind='mesh'):
        payload = (self.root / path).read_bytes()
        return dict(id=ident, version='1.0.0', path=path,
                    sha256=hashlib.sha256(payload).hexdigest(), kind=kind)

    def costume(self, ident, variant_path, approval, accessory_paths):
        doc = sample('costume')
        doc.update(id=ident, identity_id='milo', approval=approval)
        doc['variant'] = self.asset_ref(variant_path, ident + '-variant')
        doc['accessories'] = [self.asset_ref(path, ident + '-accessory-' + str(i), 'accessory')
                              for i, path in enumerate(accessory_paths)]
        doc['material_overrides'] = []
        doc['scope'].update(project_id='project', world_id='world', timeline_id='main',
                            branch_id='master', entity_ids=['milo-entity'],
                            shot_ids=['a', 'b'], start=dict(numerator=0, denominator=1),
                            end=dict(numerator=10, denominator=1))
        return doc

    def state(self, folder, shot, costume_ref, time):
        state = sample('character-state')
        state['revision']['identity_id'] = 'milo'
        state['animation'] = None
        state['pose'] = None
        state['state']['query']['project_revision'] = self.asset_ref(
            'project.bin', 'project-r1', 'project')
        state['state'].update(entity_id='milo-entity', source_evaluation=self.asset_ref(
            folder + '/body.bin', folder + '-eval', 'evaluation'))
        state['state']['query'].update(world_id='world', timeline_id='main', branch_id='master',
                                       story_time=dict(numerator=time, denominator=1),
                                       presentation_time=dict(numerator=time, denominator=1),
                                       boundary='after')
        state['costume'] = deepcopy(costume_ref)
        return state

    def event(self):
        event = sample('event')
        event.update(event_id='switch-blue', world_id='world', timeline_id='main', branch_id='master',
                     event_type='set-costume', entity_ids=['milo-entity'],
                     story_time=dict(numerator=1, denominator=1),
                     presentation_time=dict(numerator=1, denominator=1))
        event['payload'] = self.alt_ref
        return event

    def test_inherits_across_separate_scene_folders_and_returns_detached_state(self):
        result = advance_costume_state(self.root, self.previous, self.following, self.identity_ref)
        self.assertEqual(result['classification'], 'inherited')
        self.assertEqual(result['state']['costume'], self.base_ref)
        self.assertIsNot(result['state'], self.following)
        result['state']['expressions'].append('detached')
        self.assertEqual(self.following['expressions'], [])

    def test_approved_switch_requires_explicit_boundary_event(self):
        next_state = deepcopy(self.following)
        next_state['costume'] = self.alt_ref
        with self.assertRaisesRegex(ValueError, 'event'):
            advance_costume_state(self.root, self.previous, next_state, self.identity_ref)
        result = advance_costume_state(self.root, self.previous, next_state,
                                       self.identity_ref, self.event())
        self.assertEqual(result['classification'], 'authorized-change')
        self.assertEqual(result['state']['costume'], self.alt_ref)

    def test_wrong_identity_pending_approval_stale_accessory_and_scope_are_rejected(self):
        wrong = deepcopy(self.identity)
        wrong['identity_id'] = 'other'
        self.save_doc('other-identity.json', wrong)
        wrong_ref = self.doc_ref('other-identity.json', wrong, 'identity', 'other')
        with self.assertRaisesRegex(ValueError, 'identity'):
            advance_costume_state(self.root, self.previous, self.following, wrong_ref)

        pending = deepcopy(self.alt)
        pending['id'] = 'pending'
        pending['approval'] = 'pending'
        self.save_doc('pending.json', pending)
        pending_ref = self.doc_ref('pending.json', pending, 'costume', 'pending')
        pending_identity = deepcopy(self.identity)
        pending_identity['approved_costumes'].append(pending_ref)
        self.save_doc('pending-identity.json', pending_identity)
        pending_identity_ref = self.doc_ref('pending-identity.json', pending_identity, 'identity', 'milo')
        changed = deepcopy(self.following)
        changed['costume'] = pending_ref
        with self.assertRaisesRegex(ValueError, 'approval'):
            advance_costume_state(self.root, self.previous, changed, pending_identity_ref,
                                  self.event())

        (self.root / 'shot-a/hat.bin').write_bytes(b'stale accessory bytes')
        with self.assertRaisesRegex(ValueError, 'HASH|hash|reference'):
            advance_costume_state(self.root, self.previous, self.following, self.identity_ref)
        (self.root / 'shot-a/hat.bin').write_bytes(b'hat bytes')

        outside = deepcopy(self.alt)
        outside['id'] = 'outside'
        outside['scope']['shot_ids'] = ['c']
        self.save_doc('outside.json', outside)
        outside_ref = self.doc_ref('outside.json', outside, 'costume', 'outside')
        outside_identity = deepcopy(self.identity)
        outside_identity['approved_costumes'].append(outside_ref)
        self.save_doc('outside-identity.json', outside_identity)
        outside_identity_ref = self.doc_ref('outside-identity.json', outside_identity, 'identity', 'milo')
        changed['costume'] = outside_ref
        with self.assertRaisesRegex(ValueError, 'scope'):
            advance_costume_state(self.root, self.previous, changed, outside_identity_ref,
                                  self.event(), shot_id='c')

    def test_registry_identity_membership_uses_exact_stored_document(self):
        with IdentityRegistry(self.root / 'identity.sqlite', asset_root=self.root) as registry:
            registry.create_identity(self.identity)
            altered = deepcopy(self.identity)
            altered['display_name'] = 'A different identity document'
            self.save_doc('altered-identity.json', altered)
            altered_ref = self.doc_ref('altered-identity.json', altered, 'identity', 'milo')
            with self.assertRaisesRegex(ValueError, 'registry'):
                advance_costume_state(self.root, self.previous, self.following,
                                      altered_ref, registry=registry)

    def test_resolve_saved_state_document_by_exact_reference(self):
        state_path = self.root / 'shot-b/state.json'
        state_path.write_bytes(canonical_bytes(self.following))
        state_ref = dict(id='milo-entity', version='1.0.0', path='shot-b/state.json',
                         sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),
                         kind='character-state')
        reopened = resolve_state(self.root, state_ref, self.identity_ref,
                                 entity_id='milo-entity',
                                 query=self.following['state']['query'])
        self.assertEqual(reopened['costume'], self.base_ref)
        self.assertEqual(reopened['revision'], self.following['revision'])

    def test_unexplained_reset_and_missing_evidence_are_distinguished_and_refs_survive_reload(self):
        dropped = deepcopy(self.following)
        dropped['costume'] = None
        reset = advance_costume_state(self.root, self.previous, dropped, self.identity_ref)
        self.assertEqual(reset['classification'], 'unexplained-reset')
        missing = deepcopy(self.following)
        missing['costume']['sha256'] = '0' * 64
        unresolved = advance_costume_state(self.root, self.previous, missing, self.identity_ref)
        self.assertEqual(unresolved['classification'], 'missing-evidence')

        advanced = advance_costume_state(self.root, self.previous, self.following, self.identity_ref)
        saved = self.root / 'shot-b/saved-state.json'
        saved.write_bytes(canonical_bytes(advanced['state']))
        reopened = json.loads(saved.read_bytes())
        self.assertEqual(reopened['costume'], self.base_ref)
        self.assertEqual(reopened['state']['source_evaluation'],
                         self.following['state']['source_evaluation'])


if __name__ == '__main__':
    unittest.main()
