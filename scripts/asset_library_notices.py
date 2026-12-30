"""Read-only change feed for exact project asset bindings."""
from copy import deepcopy
import json

from asset_library_contracts import validate
from asset_library_versions import AssetVersions, MAX_BINDINGS, MAX_EVENTS
from rig_errors import RigError

OBSERVATION_VERSION = 1
MAX_OBSERVATION_BYTES = 1024 * 1024


def _unresolved(slot, binding, error):
    return dict(slot=slot, library=binding['library'], reference=deepcopy(binding['reference']),
                reason=str(error))


def _validate_observation(value, project_id):
    if value is None:
        return {'schema_version': OBSERVATION_VERSION, 'project_id': project_id,
                'binding_revision': 0, 'slots': {}}
    if (not isinstance(value, dict) or set(value) !=
            {'schema_version', 'project_id', 'binding_revision', 'slots'}
            or value['schema_version'] != OBSERVATION_VERSION or value['project_id'] != project_id
            or type(value['binding_revision']) is not int or value['binding_revision'] < 0
            or not isinstance(value['slots'], dict) or len(value['slots']) > MAX_BINDINGS):
        raise ValueError('Invalid or oversized project notice observation.')
    if len(json.dumps(value, sort_keys=True, separators=(',', ':')).encode('utf-8')) > MAX_OBSERVATION_BYTES:
        raise ValueError('Project notice observation exceeds its portable size bound.')
    for slot, record in value['slots'].items():
        if (not isinstance(slot, str) or not isinstance(record, dict)
                or set(record) != {'binding', 'lifecycle_revision'}
                or type(record['lifecycle_revision']) is not int
                or not 0 <= record['lifecycle_revision'] <= MAX_EVENTS):
            raise ValueError('Malformed project notice slot observation.')
        binding = record['binding']
        if (not isinstance(binding, dict) or set(binding) != {'library', 'reference'}
                or not isinstance(binding['library'], str) or not 1 <= len(binding['library']) <= 64):
            raise ValueError('Malformed project notice binding observation.')
        validate(binding['reference'], 'AssetRef')
    return deepcopy(value)


def project_notices(resolver, project_id, observation=None):
    """Compare an earlier portable observation with current project pins.

    The feed only reads binding and lifecycle state. Unresolved slots retain
    their prior observation so a later call can retry them.
    """
    before = _validate_observation(observation, project_id)
    current = resolver.bindings(project_id)
    if len(current['bindings']) > MAX_BINDINGS or current['revision'] > MAX_EVENTS:
        raise ValueError('Project binding state exceeds notice limits.')
    changes, unresolved = [], []
    next_slots = deepcopy(before['slots'])
    active = current['bindings']

    for slot in sorted(set(before['slots']) | set(active)):
        old = before['slots'].get(slot)
        binding = active.get(slot)
        if binding is None:
            changes.append(dict(kind='binding_removed', slot=slot, previous=deepcopy(old['binding'])))
            next_slots.pop(slot, None)
            continue
        if old is not None and old['binding'] != binding:
            changes.append(dict(kind='binding_changed', slot=slot,
                                previous=deepcopy(old['binding']), current=deepcopy(binding)))
        try:
            # An earlier scope with the same identity shadows this pin. Surface
            # it instead of silently treating the pin as the visible choice.
            resolver.load(binding)  # exact manifest and required payload verification
            selected = resolver.select(binding['reference']['id'])
            if selected['library'] != binding['library']:
                raise RigError('LIBRARY_VERSION_SHADOWED',
                               f"Pinned library is shadowed by configured scope '{selected['library']}'.")
            state = AssetVersions(resolver.libraries[binding['library']]).state(binding['reference']['id'])
        except (RigError, KeyError, OSError, ValueError) as error:
            unresolved.append(_unresolved(slot, binding, error))
            continue

        # A newly seen or rebound pin starts at the current lifecycle head;
        # report lifecycle events only for a pin already under observation.
        start_revision = (old['lifecycle_revision'] if old is not None
                          and old['binding'] == binding else state['revision'])
        if start_revision > state['revision']:
            unresolved.append(_unresolved(slot, binding, 'Lifecycle revision moved behind the observation.'))
            continue
        for index, event in enumerate(state['history'], 1):
            if index <= start_revision:
                continue
            notice = dict(kind=event['operation'], revision=index, reference=deepcopy(event['reference']))
            if event['operation'] == 'deprecate':
                notice['deprecated_pin'] = event['reference'] == binding['reference']
            if event['reason']:
                notice['reason'] = event['reason']
            # Merge same lifecycle decision across every slot that pins it.
            group = next((item for item in changes if item.get('_group') ==
                          (binding['library'], binding['reference']['id'], index)), None)
            if group is None:
                group = dict(kind='lifecycle', library=binding['library'], asset_id=binding['reference']['id'],
                             operation=notice['kind'], revision=index, reference=notice['reference'], slots=[])
                if 'reason' in notice: group['reason'] = notice['reason']
                group['_group'] = (binding['library'], binding['reference']['id'], index)
                changes.append(group)
            if slot not in group['slots']:
                group['slots'].append(slot)
            if notice.get('deprecated_pin'):
                group['deprecated_slots'] = sorted(set(group.get('deprecated_slots', []) + [slot]))
        next_slots[slot] = dict(binding=deepcopy(binding), lifecycle_revision=state['revision'])

    for item in changes:
        item.pop('_group', None)
        if 'slots' in item:
            item['slots'].sort()
    candidate = dict(schema_version=OBSERVATION_VERSION, project_id=project_id,
                     binding_revision=(before['binding_revision'] if unresolved else current['revision']),
                     slots=next_slots)
    if len(json.dumps(candidate, sort_keys=True, separators=(',', ':')).encode('utf-8')) > MAX_OBSERVATION_BYTES:
        raise ValueError('Project notice observation exceeds its portable size bound.')
    return dict(changes=changes, observation=candidate, unresolved=unresolved)
