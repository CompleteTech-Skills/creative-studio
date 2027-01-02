"""Deterministic event ordering for continuity state evaluators."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from continuity_events import order_events


def event(event_id, *, story=0, presentation=0, priority=0, prerequisites=(),
          world='world-a', timeline='timeline-a', branch='branch-a', payload_id=None):
    """Build an admitted-shape event record with opaque payload references."""
    story_numerator, story_denominator = story if isinstance(story, tuple) else (story, 1)
    return {
        'schema_version': '1.0.0',
        'kind': 'continuity-event',
        'event_id': event_id,
        'world_id': world,
        'timeline_id': timeline,
        'branch_id': branch,
        'story_time': {'numerator': story_numerator, 'denominator': story_denominator},
        'presentation_time': {'numerator': presentation, 'denominator': 1},
        'priority': priority,
        'event_type': 'set-fact',
        'entity_ids': ['entity-a'],
        'prerequisites': list(prerequisites),
        'payload': {
            'id': payload_id or 'payload-' + event_id,
            'version': '1.0.0',
            'path': 'events/' + event_id + '.json',
            'sha256': 'a' * 64,
            'kind': 'continuity-state',
        },
        'provenance': {
            'origin': 'authored', 'fixture': False, 'attribution': 'test fixture',
            'license': 'test', 'created_at': '2026-01-01T00:00:00Z',
            'native_receipts': [],
        },
    }


def query(records, *, at=0, boundary='after', **scope):
    return order_events(records, world_id=scope.get('world_id', 'world-a'),
                        timeline_id=scope.get('timeline_id', 'timeline-a'),
                        branch_id=scope.get('branch_id', 'branch-a'),
                        story_time={'numerator': at, 'denominator': 1},
                        boundary=boundary)


class ContinuityEventOrderingTests(unittest.TestCase):
    def test_story_order_dependencies_ties_and_flashback_presentation(self):
        # A flashback is shown first but belongs later in chronological story time.
        late = event('z-late', story=2, presentation=-4)
        first = event('a-first', story=0, presentation=4)
        dependent = event('b-dependent', story=1, presentation=-3,
                          priority=0, prerequisites=['c-prerequisite'])
        prerequisite = event('c-prerequisite', story=1, presentation=8,
                             priority=99)
        ordered = query([late, dependent, first, prerequisite], at=2)
        self.assertEqual([item['event_id'] for item in ordered],
                         ['a-first', 'c-prerequisite', 'b-dependent', 'z-late'])
        self.assertIs(ordered[-1]['payload'], late['payload'])

        # Priority then stable event identity resolve otherwise simultaneous ties.
        tied = [event('tie-z', priority=4), event('tie-b', priority=2),
                event('tie-a', priority=2)]
        self.assertEqual([item['event_id'] for item in query(tied)],
                         ['tie-a', 'tie-b', 'tie-z'])

    def test_fractional_story_times_are_compared_exactly(self):
        records = [event('half', story=(1, 2)), event('third', story=(1, 3))]
        self.assertEqual([item['event_id'] for item in query(records, at=1)],
                         ['third', 'half'])

    def test_identical_redelivery_conflict_and_branch_scope(self):
        original = event('same-id')
        duplicate = deepcopy(original)
        other_branch = event('same-id', branch='branch-b', payload_id='branch-payload')
        result = query([original, duplicate, other_branch])
        self.assertEqual([item['event_id'] for item in result], ['same-id'])
        self.assertIs(result[0]['payload'], original['payload'])

        conflict = deepcopy(original)
        conflict['priority'] = 7
        with self.assertRaisesRegex(ValueError, 'same-id'):
            query([original, conflict])

        branch_only = event('needs-other-branch', prerequisites=['same-id'])
        with self.assertRaisesRegex(ValueError, 'same-id'):
            query([other_branch, branch_only])

    def test_boundaries_exact_times_and_repeated_queries_are_pure(self):
        records = [event('before', story=-1), event('at', story=3),
                   event('after', story=4)]
        saved = deepcopy(records)
        self.assertEqual([e['event_id'] for e in query(records, at=3, boundary='before')],
                         ['before'])
        self.assertEqual([e['event_id'] for e in query(records, at=3, boundary='after')],
                         ['before', 'at'])
        self.assertEqual([e['event_id'] for e in query(records, at=3, boundary='terminal')],
                         ['before', 'at'])
        self.assertEqual(query(records, at=3, boundary='after'),
                         query(list(reversed(records)), at=3, boundary='after'))
        self.assertEqual(records, saved)

    def test_missing_future_cyclic_prerequisites_and_bound(self):
        with self.assertRaisesRegex(ValueError, 'missing-event'):
            query([event('needs-missing', prerequisites=['missing-event'])])
        with self.assertRaisesRegex(ValueError, 'future-event'):
            query([event('future-event', story=2),
                   event('needs-future', story=1, prerequisites=['future-event'])], at=2)
        cycle_a = event('cycle-a', prerequisites=['cycle-b'])
        cycle_b = event('cycle-b', prerequisites=['cycle-a'])
        with self.assertRaisesRegex(ValueError, 'cycle-a|cycle-b'):
            query([cycle_a, cycle_b])
        with self.assertRaisesRegex(ValueError, 'cycle-a|cycle-b'):
            query([cycle_a, cycle_b], at=-1, boundary='before')
        with self.assertRaisesRegex(ValueError, '(?i)limit|bound|maximum'):
            order_events([event('one'), event('two')], world_id='world-a',
                         timeline_id='timeline-a', branch_id='branch-a',
                         story_time={'numerator': 0, 'denominator': 1},
                         boundary='after', max_events=1)


if __name__ == '__main__':
    unittest.main()
