"""Unit tests for the set-fact portion of continuity narrative replay."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from continuity_contracts import canonical_bytes, validate_document
from continuity_narrative_facts import (
    canonical_fact_id,
    lookup_fact,
    replay_narrative_facts,
)


def _write_ref(root: Path, rel_path: str, data: dict, *, ref_id: str, kind: str = 'continuity-state',
               version: str = '1.0.0') -> dict:
    raw = canonical_bytes(data)
    target = root / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    return {
        'id': ref_id,
        'version': version,
        'path': rel_path,
        'sha256': hashlib.sha256(raw).hexdigest(),
        'kind': kind,
    }


def _make_query(project_ref: dict, *, world='world-a', timeline='timeline-a',
                branch='branch-a', story=(0, 1), presentation=(0, 1),
                boundary='after') -> dict:
    return {
        'project_revision': deepcopy(project_ref),
        'world_id': world,
        'timeline_id': timeline,
        'branch_id': branch,
        'story_time': {'numerator': story[0], 'denominator': story[1]},
        'presentation_time': {'numerator': presentation[0], 'denominator': presentation[1]},
        'boundary': boundary,
    }


def _initial_state(project_ref: dict, *, story=(0, 1), boundary='before',
                   world='world-a', timeline='timeline-a', branch='branch-a') -> dict:
    return validate_document({
        'schema_version': '1.0.0',
        'kind': 'continuity-narrative-state',
        'query': _make_query(project_ref, world=world, timeline=timeline,
                             branch=branch, story=story, boundary=boundary),
        'facts': [],
        'completed_events': [],
        'source_events': [],
    }, 'narrative-state')


def _make_event(event_id: str, payload_ref: dict, *, story=(0, 1), presentation=(0, 1),
                priority=0, prerequisites=(), world='world-a', timeline='timeline-a',
                branch='branch-a', entity_ids=('entity-a',), event_type='set-fact') -> dict:
    return {
        'schema_version': '1.0.0',
        'kind': 'continuity-event',
        'event_id': event_id,
        'world_id': world,
        'timeline_id': timeline,
        'branch_id': branch,
        'story_time': {'numerator': story[0], 'denominator': story[1]},
        'presentation_time': {'numerator': presentation[0], 'denominator': presentation[1]},
        'priority': priority,
        'event_type': event_type,
        'entity_ids': list(entity_ids),
        'prerequisites': list(prerequisites),
        'payload': deepcopy(payload_ref),
        'provenance': {
            'origin': 'authored',
            'fixture': True,
            'attribution': 'unit test fixture',
            'license': 'Apache-2.0',
            'created_at': '2026-01-01T00:00:00Z',
            'native_receipts': [],
        },
    }


def _set_fact_payload(*, scope: str, fact_id: str, value=None, evidence=(),
                      causes=(), scene_id=None, character_id=None,
                      expires_at=None, unset=False) -> dict:
    payload = {
        'schema_version': '1.0.0',
        'kind': 'continuity-set-fact',
        'scope': scope,
        'fact_id': fact_id,
        'evidence': list(evidence),
        'causes': list(causes),
    }
    if unset:
        payload['unset'] = True
    else:
        payload['value'] = value
    if scene_id is not None:
        payload['scene_id'] = scene_id
    if character_id is not None:
        payload['character_id'] = character_id
    if expires_at is not None:
        payload['expires_at'] = {'numerator': expires_at[0], 'denominator': expires_at[1]}
    return payload


class ContinuityNarrativeFactsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.project_ref = _write_ref(
            self.root, 'project/rev-1.json', {'project': 'demo'},
            ref_id='proj-rev-1', kind='project-revision',
        )
        self.evidence_ref = _write_ref(
            self.root, 'evidence/note-1.json', {'note': 'observed in scene 1'},
            ref_id='ev-note-1', kind='evidence',
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _event_with_payload(self, event_id, payload, **kwargs):
        payload_ref = _write_ref(
            self.root, f'events/{event_id}.json', payload,
            ref_id=f'payload-{event_id}', kind='continuity-state',
        )
        return _make_event(event_id, payload_ref, **kwargs)

    def test_two_scene_sequence_isolation_expiry_null_and_saved_state_replay(self):
        state0 = _initial_state(self.project_ref, story=(0, 1), boundary='before')

        # Scene 1 (t=0..1): world fact, explicit null, Alice knows code (true),
        # Bob explicitly does not know code (false), scene-local fact, expiring temp fact.
        e_world = self._event_with_payload(
            'e1-world-door',
            _set_fact_payload(
                scope='world', fact_id='door-locked', value=True,
                evidence=[self.evidence_ref],
            ),
            story=(0, 1),
        )
        e_null = self._event_with_payload(
            'e2-explicit-null',
            _set_fact_payload(
                scope='global', fact_id='motive', value=None,
                evidence=[self.evidence_ref],
            ),
            story=(0, 1), priority=1,
        )
        e_alice = self._event_with_payload(
            'e3-alice-knows',
            _set_fact_payload(
                scope='character', character_id='alice', fact_id='door-code', value='4242',
                evidence=[self.evidence_ref], causes=['e1-world-door'],
            ),
            story=(1, 1), prerequisites=['e1-world-door'], entity_ids=['alice'],
        )
        e_bob = self._event_with_payload(
            'e4-bob-false',
            _set_fact_payload(
                scope='character', character_id='bob', fact_id='knows-code', value=False,
            ),
            story=(1, 1), entity_ids=['bob'],
        )
        e_scene1 = self._event_with_payload(
            'e5-scene1-alarm',
            _set_fact_payload(
                scope='scene', scene_id='scene-1', fact_id='alarm-muted', value=True,
            ),
            story=(1, 1),
        )
        e_temp = self._event_with_payload(
            'e6-temp-flare',
            _set_fact_payload(
                scope='temporary', fact_id='flare-lit', value=True,
                expires_at=(2, 1),
            ),
            story=(1, 1),
        )
        # Scene 2 (t=2): scene-2 fact; e_scene1 ends with scene-1, e_temp expires at t=2.
        e_scene2 = self._event_with_payload(
            'e7-scene2-rain',
            _set_fact_payload(
                scope='scene', scene_id='scene-2', fact_id='raining', value=True,
            ),
            story=(2, 1), prerequisites=['e3-alice-knows'],
        )
        # Repeated delivery of an identical event must be idempotent.
        e_alice_dup = deepcopy(e_alice)
        # Event on another branch must be ignored.
        e_other_branch = self._event_with_payload(
            'e8-other-branch',
            _set_fact_payload(scope='global', fact_id='branch-secret', value='hidden'),
            story=(1, 1), branch='branch-b',
        )

        events = [e_world, e_null, e_alice, e_alice_dup, e_bob, e_scene1, e_temp,
                  e_scene2, e_other_branch]

        # Replay scene 1 (t=1, after).
        q1 = _make_query(self.project_ref, story=(1, 1), boundary='after')
        state1 = replay_narrative_facts(state0, events, self.root, query=q1, active_scene='scene-1')
        validate_document(state1, 'narrative-state')

        # Character knowledge is isolated; unknown != false != null.
        self.assertEqual(
            lookup_fact(state1, canonical_fact_id('character', 'door-code', character_id='alice'))[:2],
            ('known', '4242'),
        )
        self.assertEqual(
            lookup_fact(state1, canonical_fact_id('character', 'door-code', character_id='bob'))[:2],
            ('unknown', None),
        )
        self.assertEqual(
            lookup_fact(state1, canonical_fact_id('character', 'knows-code', character_id='bob'))[:2],
            ('known', False),
        )
        self.assertEqual(
            lookup_fact(state1, canonical_fact_id('global', 'motive'))[:2],
            ('null', None),
        )
        # World, scene-1 and temp facts are active at t=1.
        self.assertEqual(
            lookup_fact(state1, canonical_fact_id('world', 'door-locked', world_id='world-a'))[:2],
            ('known', True),
        )
        self.assertEqual(
            lookup_fact(state1, canonical_fact_id('scene', 'alarm-muted', scene_id='scene-1'))[:2],
            ('known', True),
        )
        self.assertEqual(
            lookup_fact(state1, canonical_fact_id('temporary', 'flare-lit'))[:2],
            ('known', True),
        )
        # Branch-b event and scene-2 event (t=2) are excluded.
        self.assertEqual(
            lookup_fact(state1, canonical_fact_id('global', 'branch-secret'))[0],
            'unknown',
        )
        self.assertEqual(
            lookup_fact(state1, canonical_fact_id('scene', 'raining', scene_id='scene-2'))[0],
            'unknown',
        )
        # Evidence includes both explicit evidence and event payload ref; duplicate collapsed.
        alice_evidence = lookup_fact(
            state1, canonical_fact_id('character', 'door-code', character_id='alice')
        )[2]
        evidence_paths = {item['path'] for item in alice_evidence}
        self.assertIn(self.evidence_ref['path'], evidence_paths)
        self.assertIn(e_alice['payload']['path'], evidence_paths)
        self.assertEqual(len(state1['completed_events']), len(set(state1['completed_events'])))
        self.assertEqual(state1['completed_events'].count('e3-alice-knows'), 1)

        # Persist state1 to disk and reload (simulate restart / saved state).
        saved_state1 = json.loads(json.dumps(state1))
        reloaded_state1 = validate_document(saved_state1, 'narrative-state')

        # Replay scene 2 (t=2, after) from saved state and from the beginning.
        q2 = _make_query(self.project_ref, story=(2, 1), boundary='after')
        from_saved = replay_narrative_facts(
            reloaded_state1, events, self.root, query=q2, active_scene='scene-2',
        )
        from_beginning = replay_narrative_facts(
            state0, events, self.root, query=q2, active_scene='scene-2',
        )
        validate_document(from_saved, 'narrative-state')
        self.assertEqual(from_saved, from_beginning)

        # Scene-1 fact and temporary fact expiring at t=2 have ended.
        self.assertEqual(
            lookup_fact(from_saved, canonical_fact_id('scene', 'alarm-muted', scene_id='scene-1'))[0],
            'unknown',
        )
        self.assertEqual(
            lookup_fact(from_saved, canonical_fact_id('temporary', 'flare-lit'))[0],
            'unknown',
        )
        # World, global null, character knowledge, and scene-2 fact persist.
        self.assertEqual(
            lookup_fact(from_saved, canonical_fact_id('scene', 'raining', scene_id='scene-2'))[:2],
            ('known', True),
        )
        self.assertEqual(
            lookup_fact(from_saved, canonical_fact_id('world', 'door-locked', world_id='world-a'))[:2],
            ('known', True),
        )
        self.assertEqual(
            lookup_fact(from_saved, canonical_fact_id('global', 'motive'))[:2],
            ('null', None),
        )

    def test_tampered_payload_rejected_without_partial_mutation(self):
        state0 = _initial_state(self.project_ref, story=(0, 1), boundary='before')
        state_copy = deepcopy(state0)
        e1 = self._event_with_payload(
            'e1-ok', _set_fact_payload(scope='global', fact_id='safe', value=True),
            story=(0, 1),
        )
        e2 = self._event_with_payload(
            'e2-tampered', _set_fact_payload(scope='global', fact_id='bad', value=True),
            story=(1, 1),
        )
        # Tamper with payload file bytes after recording SHA-256.
        tampered = self.root / e2['payload']['path']
        tampered.write_bytes(b'{"tampered":true}')

        q = _make_query(self.project_ref, story=(1, 1), boundary='after')
        with self.assertRaisesRegex(ValueError, 'CONTINUITY_HASH'):
            replay_narrative_facts(state0, [e1, e2], self.root, query=q)
        self.assertEqual(state0, state_copy)

    def test_missing_prerequisite_and_conflicting_duplicate_rejected_without_mutation(self):
        state0 = _initial_state(self.project_ref, story=(0, 1), boundary='before')
        state_copy = deepcopy(state0)
        e_missing = self._event_with_payload(
            'e1-needs-missing',
            _set_fact_payload(scope='global', fact_id='x', value=1),
            story=(0, 1), prerequisites=['does-not-exist'],
        )
        q = _make_query(self.project_ref, story=(0, 1), boundary='after')
        with self.assertRaisesRegex(ValueError, 'does-not-exist'):
            replay_narrative_facts(state0, [e_missing], self.root, query=q)
        self.assertEqual(state0, state_copy)

        e_orig = self._event_with_payload(
            'e-dup', _set_fact_payload(scope='global', fact_id='x', value=1),
            story=(0, 1),
        )
        e_conflict = deepcopy(e_orig)
        e_conflict['priority'] = 9
        with self.assertRaisesRegex(ValueError, 'CONTINUITY_EVENT_CONFLICT'):
            replay_narrative_facts(state0, [e_orig, e_conflict], self.root, query=q)
        self.assertEqual(state0, state_copy)

    def test_overwritten_temporary_fact_uses_latest_expiry(self):
        state0 = _initial_state(self.project_ref, story=(0, 1), boundary='before')
        e1 = self._event_with_payload(
            'e1-temp-short',
            _set_fact_payload(scope='temporary', fact_id='buff', value='short', expires_at=(2, 1)),
            story=(0, 1),
        )
        e2 = self._event_with_payload(
            'e2-temp-extended',
            _set_fact_payload(scope='temporary', fact_id='buff', value='long', expires_at=(5, 1)),
            story=(1, 1), prerequisites=['e1-temp-short'],
        )
        events = [e1, e2]
        q1 = _make_query(self.project_ref, story=(1, 1), boundary='after')
        q3 = _make_query(self.project_ref, story=(3, 1), boundary='after')
        state1 = replay_narrative_facts(state0, events, self.root, query=q1)
        from_saved = replay_narrative_facts(state1, events, self.root, query=q3)
        from_beginning = replay_narrative_facts(state0, events, self.root, query=q3)
        self.assertEqual(from_saved, from_beginning)
        self.assertEqual(
            lookup_fact(from_saved, canonical_fact_id('temporary', 'buff'))[:2],
            ('known', 'long'),
        )

    def test_unset_removes_fact_and_non_set_fact_events_ignored(self):
        state0 = _initial_state(self.project_ref, story=(0, 1), boundary='before')
        e1 = self._event_with_payload(
            'e1-set', _set_fact_payload(scope='global', fact_id='flag', value=True),
            story=(0, 1),
        )
        e_other = self._event_with_payload(
            'e2-other', {'kind': 'spawn-payload'}, story=(1, 1), event_type='spawn',
        )
        e3 = self._event_with_payload(
            'e3-unset', _set_fact_payload(scope='global', fact_id='flag', unset=True),
            story=(2, 1), prerequisites=['e1-set'],
        )
        q1 = _make_query(self.project_ref, story=(1, 1), boundary='after')
        state1 = replay_narrative_facts(state0, [e1, e_other, e3], self.root, query=q1)
        self.assertEqual(
            lookup_fact(state1, canonical_fact_id('global', 'flag'))[:2],
            ('known', True),
        )
        self.assertEqual(state1['completed_events'], ['e1-set'])

        q2 = _make_query(self.project_ref, story=(2, 1), boundary='after')
        state2 = replay_narrative_facts(state1, [e1, e_other, e3], self.root, query=q2)
        self.assertEqual(
            lookup_fact(state2, canonical_fact_id('global', 'flag'))[0],
            'unknown',
        )

    def test_query_scope_mismatch_and_backward_time_rejected(self):
        state0 = _initial_state(self.project_ref, story=(2, 1), boundary='after')
        wrong_branch = _make_query(self.project_ref, story=(2, 1), branch='branch-b')
        with self.assertRaisesRegex(ValueError, 'CONTINUITY_SCOPE'):
            replay_narrative_facts(state0, [], self.root, query=wrong_branch)
        earlier = _make_query(self.project_ref, story=(1, 1), boundary='after')
        with self.assertRaisesRegex(ValueError, 'CONTINUITY_TIME'):
            replay_narrative_facts(state0, [], self.root, query=earlier)


if __name__ == '__main__':
    unittest.main()
