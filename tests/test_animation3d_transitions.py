"""Deterministic, side-effect-free state-machine transition selection."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from animation3d_contracts import validate_contract
from animation3d_transitions import select_transition
from animation3d_test_helpers import samples
from rig_errors import RigError


def transition(identifier, source, destination, priority, conditions, **extra):
    return dict(id=identifier, from_state=source, to_state=destination,
                conditions=conditions, condition_mode='all', priority=priority,
                duration_frames=1, blend_curve='linear', interruption_policy='none', **extra)


class TransitionSelectionTests(unittest.TestCase):
    def machine(self):
        machine = samples()['state-machine']
        machine['parameters'] = [dict(name='moving', type='bool', default=False),
                                dict(name='speed', type='float', default=0),
                                dict(name='jump', type='trigger', default=False)]
        machine['states'] = [dict(id=name, name=name.title(), clip=dict(id='clip-' + name,
            version='1.0.0', path=name + '.json', sha256='a' * 64, kind='clip'), playback_speed=1)
            for name in ('idle', 'walk', 'jump')]
        machine['initial_state'] = 'idle'
        machine['transitions'] = [
            transition('idle-walk', 'idle', 'walk', 10, [dict(parameter='moving', operator='eq', value=True)]),
            transition('walk-idle', 'walk', 'idle', 10, [dict(parameter='moving', operator='eq', value=False)]),
            transition('idle-jump', 'idle', 'jump', 20, [dict(parameter='jump', operator='triggered')]),
            transition('walk-jump', 'walk', 'jump', 20, [dict(parameter='jump', operator='triggered')]),
            transition('jump-idle', 'jump', 'idle', 10, [dict(parameter='speed', operator='eq', value=0)]),
        ]
        return machine

    def choose(self, machine, state='idle', updates=None, triggers=(), progress=0, markers=()):
        return select_transition(machine, state, updates or {}, triggers, progress, markers)

    def test_idle_walk_jump_and_highest_priority_wins_consuming_its_trigger(self):
        machine = self.machine()
        machine['transitions'].append(transition('idle-walk-fast', 'idle', 'walk', 25,
            [dict(parameter='moving', operator='eq', value=True)]))
        validate_contract(machine)
        result = self.choose(machine, updates={'moving': True}, triggers={'jump'})
        self.assertEqual(result['transition']['id'], 'idle-walk-fast')
        self.assertEqual(result['remaining_triggers'], {'jump'})
        result = self.choose(machine, state='idle', triggers={'jump'})
        self.assertEqual(result['transition']['id'], 'idle-jump')
        self.assertEqual(result['remaining_triggers'], set())
        result = self.choose(machine, state='jump', updates={'speed': 0})
        self.assertEqual(result['transition']['id'], 'jump-idle')

    def test_false_is_not_zero_and_condition_groups_use_contract_types(self):
        machine = self.machine()
        # A bool equality with false must match false, while numeric zero is invalid.
        result = self.choose(machine, state='walk', updates={'moving': False, 'speed': 0})
        self.assertEqual(result['transition']['id'], 'walk-idle')
        with self.assertRaises(RigError):
            self.choose(machine, updates={'moving': 0})

    def test_exit_gates_need_progress_and_crossed_marker_even_when_arriving_late(self):
        machine = self.machine()
        machine['transitions'][0]['exit_time_normalized'] = .75
        machine['transitions'][0]['exit_marker'] = 'foot_down'
        validate_contract(machine)
        self.assertIsNone(self.choose(machine, updates={'moving': True}, progress=.9)['transition'])
        self.assertEqual(self.choose(machine, updates={'moving': True}, progress=.9,
                                     markers={'foot_down'})['transition']['id'], 'idle-walk')
        self.assertIsNone(self.choose(machine, updates={'moving': True}, progress=.74,
                                      markers={'foot_down'})['transition'])

    def test_any_groups_and_wildcard_sources_are_evaluated(self):
        machine = self.machine()
        wildcard = transition('any-jump', '*', 'jump', 30,
                              [dict(parameter='jump', operator='triggered')])
        machine['transitions'].append(wildcard)
        validate_contract(machine)
        self.assertEqual(self.choose(machine, state='walk', triggers={'jump'})['transition']['id'], 'any-jump')
        wildcard['condition_mode'] = 'any'
        wildcard['conditions'].append(dict(parameter='moving', operator='eq', value=True))
        validate_contract(machine)
        self.assertEqual(self.choose(machine, state='walk', updates={'moving': True})['transition']['id'], 'any-jump')

    def test_rejections_are_reported_and_ties_are_stable(self):
        machine = self.machine()
        result = self.choose(machine)
        self.assertIsNone(result['transition'])
        self.assertTrue(result['rejections'])
        # Input order cannot change the selected transition when priorities differ.
        machine['transitions'].reverse()
        a = self.choose(machine, updates={'moving': True})
        machine['transitions'].reverse()
        b = self.choose(machine, updates={'moving': True})
        self.assertEqual(a['transition']['id'], b['transition']['id'])

    def test_malformed_updates_progress_and_unknown_triggers_are_rejected(self):
        machine = self.machine()
        for updates in ({'unknown': True}, {'speed': True}, {'moving': 1}, {'jump': True}):
            with self.subTest(updates=updates), self.assertRaises(RigError):
                self.choose(machine, updates=updates)
        for progress in (-.1, 1.1, True, float('nan')):
            with self.subTest(progress=progress), self.assertRaises(RigError):
                self.choose(machine, progress=progress)
        with self.assertRaises(RigError):
            self.choose(machine, triggers={'unknown'})

    def test_selector_validates_machine_and_does_not_mutate_inputs(self):
        machine = self.machine()
        original = deepcopy(machine)
        updates, triggers = {'moving': True}, {'jump'}
        self.choose(machine, updates=updates, triggers=triggers)
        self.assertEqual(machine, original)
        self.assertEqual((updates, triggers), ({'moving': True}, {'jump'}))
        broken = deepcopy(machine)
        broken['initial_state'] = 'missing'
        with self.assertRaises(RigError):
            self.choose(broken)


if __name__ == '__main__':
    unittest.main()
