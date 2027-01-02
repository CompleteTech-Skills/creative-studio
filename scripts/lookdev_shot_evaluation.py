"""Evaluate a LookDev shot's authored overrides and animation at one frame.

This module composes the existing shot-state and track owners. Whole-property
shot overrides are applied first, then tracks sample the resulting shot state.
Each call starts from the original signed state, so frame seeks and shot order
cannot accumulate edits.
"""
from copy import deepcopy

from lookdev_contracts import canonical_bytes, content_hash
from lookdev_styles import shot_state
from lookdev_tracks import evaluate_state
from rig_errors import require


def _lookup(root, path):
    value = root
    for part in path:
        require(isinstance(value, dict) and part in value, 'LOOKDEV_SHOT_PATH',
                'Unknown continuity-lock path.')
        value = value[part]
    return value


def _restore_locked_descendants(original, replacement, path, protected):
    """Copy protected leaves back when an allowed whole-property override replaces their parent."""
    require(isinstance(original, dict) and isinstance(replacement, dict),
            'LOOKDEV_CONTINUITY_LOCK', 'Override replaces a locked descendant.')
    result = deepcopy(replacement)
    for lock in protected:
        relative = lock[len(path):]
        old = original
        new = result
        for part in relative[:-1]:
            require(isinstance(old, dict) and part in old and isinstance(new, dict) and part in new,
                    'LOOKDEV_CONTINUITY_LOCK', 'Override removes a locked descendant.')
            old, new = old[part], new[part]
        leaf = relative[-1]
        require(isinstance(old, dict) and leaf in old and isinstance(new, dict),
                'LOOKDEV_CONTINUITY_LOCK', 'Override removes a locked descendant.')
        require(leaf in new and canonical_bytes(new[leaf]) == canonical_bytes(old[leaf]),
                'LOOKDEV_CONTINUITY_LOCK', 'Override violates continuity lock at ' + '.'.join(lock))
    return result


def evaluate_shot(base, overrides, tracks, frame, *, locks=()):
    """Apply shot overrides, then evaluate animation at ``frame``.

    ``locks`` contains explicit key paths. A path can protect a namespace,
    complete property, or nested descendant, for example
    ``('materials', 'body', 'palette')``. The same paths are enforced during
    track evaluation; nested locks are preserved while whole-property shot
    overrides are prepared for the shot-state owner.
    """
    require(isinstance(base, dict) and 'sha256' in base and
            base['sha256'] == content_hash({k: v for k, v in base.items() if k != 'sha256'}),
            'LOOKDEV_SHOT_STATE', 'Signed base state changed.')
    require(isinstance(locks, (list, tuple)) and all(
        isinstance(path, (list, tuple)) and 1 <= len(path) <= 8 and
        all(isinstance(part, str) and part for part in path) for path in locks),
        'LOOKDEV_SHOT_LOCK', 'Expected explicit continuity-lock paths.')
    lock_paths = [tuple(path) for path in locks]
    require(len(lock_paths) == len(set(lock_paths)), 'LOOKDEV_SHOT_LOCK', 'Duplicate continuity lock.')
    for path in lock_paths:
        _lookup(base, path)
        require(path[0] not in ('schema_version', 'sha256'), 'LOOKDEV_SHOT_LOCK',
                'Derived state hashes cannot be locked or animated.')

    prepared = deepcopy(overrides)
    # shot_state replaces each namespace property as a whole. Preserve nested
    # locks in the candidate before handing it to that owner.
    if isinstance(prepared, dict):
        for namespace, changes in prepared.items():
            if not isinstance(changes, dict) or not isinstance(base.get(namespace), dict):
                continue
            for key, replacement in list(changes.items()):
                path = (namespace, key)
                descendants = [p for p in lock_paths if len(p) > 2 and p[:2] == path]
                if descendants and key in base[namespace]:
                    changes[key] = _restore_locked_descendants(
                        base[namespace][key], replacement, path, descendants)

    # Exact namespace/property locks use the string form supported by shot_state.
    shot_locks = []
    for path in lock_paths:
        if len(path) == 1:
            shot_locks.append(path[0])
        elif len(path) == 2:
            shot_locks.append(path[0] + '.' + path[1])
    shot = shot_state(base, prepared, locks=shot_locks)
    # Track evaluation receives the identical lock set, including nested paths.
    return evaluate_state(shot, tracks, frame, locks=[list(path) for path in lock_paths])
