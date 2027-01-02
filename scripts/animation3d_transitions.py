"""Pure deterministic selection of validated Animation3D state transitions."""
import math

from animation3d_contracts import KINDS, validate_contract
from rig_errors import require


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and abs(value) <= 1e9
    except (OverflowError, ValueError):
        return False


def select_transition(machine, current_state, parameter_updates=None,
                      pending_triggers=(), normalized_progress=0.0,
                      crossed_markers=()):
    """Return the winning transition, remaining triggers, and candidate reasons.

    The caller supplies a single playback snapshot. This function never changes
    that snapshot, advances time, or executes the selected transition.
    """
    validate_contract(machine)
    require(machine['kind'] == KINDS['state-machine'], 'ANIMATION_KIND',
            'Expected a state-machine contract.', stage='animation3d')
    state_ids = {state['id'] for state in machine['states']}
    require(type(current_state) is str and current_state in state_ids,
            'ANIMATION_STATE', 'Current state is missing.', stage='animation3d')
    require(_finite_number(normalized_progress) and 0 <= normalized_progress <= 1,
            'ANIMATION_PROGRESS', 'Normalized progress must be finite and in [0,1].',
            stage='animation3d')
    require(parameter_updates is None or isinstance(parameter_updates, dict),
            'ANIMATION_PARAMETER', 'Parameter updates must be an object.', stage='animation3d')

    params = {parameter['name']: parameter for parameter in machine['parameters']}
    values = {name: spec['default'] for name, spec in params.items()}
    for name, value in (parameter_updates or {}).items():
        require(type(name) is str and name in params, 'ANIMATION_PARAMETER',
                'Update names an unknown parameter.', stage='animation3d')
        kind = params[name]['type']
        if kind == 'bool':
            valid = type(value) is bool
        elif kind == 'float':
            valid = _finite_number(value)
        elif kind == 'int':
            valid = type(value) is int and abs(value) <= 1e9
        else:
            valid = type(value) is bool and value is False
        require(valid, 'ANIMATION_PARAMETER', 'Update type does not match parameter.',
                stage='animation3d', asset=name)
        values[name] = value

    require(isinstance(pending_triggers, (list, tuple, set, frozenset)),
            'ANIMATION_TRIGGER', 'Pending triggers must be a collection.', stage='animation3d')
    triggers = list(pending_triggers)
    require(all(type(name) is str and name in params and params[name]['type'] == 'trigger'
                for name in triggers) and len(triggers) == len(set(triggers)),
            'ANIMATION_TRIGGER', 'Pending trigger names must be unique trigger parameters.',
            stage='animation3d')
    require(isinstance(crossed_markers, (list, tuple, set, frozenset)) and
            all(type(marker) is str for marker in crossed_markers),
            'ANIMATION_MARKER', 'Crossed markers must be names.', stage='animation3d')
    markers = set(crossed_markers)

    candidates = sorted(
        machine['transitions'],
        key=lambda transition: (-transition['priority'],
                                transition['from_state'] == '*', transition['id']))
    evaluated = []
    for transition in candidates:
        reasons = []
        source_matches = transition['from_state'] in ('*', current_state)
        if not source_matches:
            reasons.append('source_not_current')
        if not source_matches:
            evaluated.append((transition, reasons, set()))
            continue
        if ('exit_time_normalized' in transition and
                normalized_progress < transition['exit_time_normalized']):
            reasons.append('exit_time_not_reached')
        if 'exit_marker' in transition and transition['exit_marker'] not in markers:
            reasons.append('exit_marker_not_crossed')

        outcomes = []
        used_triggers = set()
        for condition in transition['conditions']:
            name, operator = condition['parameter'], condition['operator']
            if operator == 'triggered':
                outcome = name in triggers
                if outcome:
                    used_triggers.add(name)
            else:
                left, right = values[name], condition['value']
                if operator == 'eq': outcome = left == right
                elif operator == 'neq': outcome = left != right
                elif operator == 'lt': outcome = left < right
                elif operator == 'lte': outcome = left <= right
                elif operator == 'gt': outcome = left > right
                else: outcome = left >= right
            outcomes.append(outcome)
        group_passes = (all(outcomes) if transition['condition_mode'] == 'all'
                        else any(outcomes))
        if not group_passes:
            reasons.append('conditions_not_satisfied')
        evaluated.append((transition, reasons, used_triggers))

    passing = [item for item in evaluated if not item[1]]
    winner = passing[0] if passing else None
    rejections = []
    for transition, reasons, _ in evaluated:
        if winner is not None and transition is winner[0]:
            continue
        if not reasons:
            reasons = ['lost_priority']
        rejections.append({'transition_id': transition['id'], 'reasons': reasons})

    remaining = set(triggers)
    selected = None
    if winner is not None:
        transition, _, used_triggers = winner
        remaining.difference_update(used_triggers)
        selected = dict(transition)
    return {'transition': selected, 'remaining_triggers': remaining,
            'rejections': rejections}
