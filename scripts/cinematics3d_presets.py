"""Versioned vintage grain documents and a display-sample preview.

The preview runs only the existing grain operation on supplied straight display
RGBA samples. It is not a renderer, backend capability probe, or look approval.
Standalone settings have content-derived versions. Explicit revisions add an
ordered history over unchanged prior bytes.
"""
from hashlib import sha256

from cinematics3d_contracts import Registry, admission, canonical_bytes, default_effect, validate_document
from cinematics3d_grain import apply_grain
from rig_errors import decode_json


_EFFECT = 'vintage/effect.json'
_STACK = 'vintage/stack.json'
_PRESET = 'vintage/preset.json'


def _reference(path, payload, document):
    return dict(id=document['id'], kind=document['kind'], version=document['version'],
                path=path, sha256=sha256(payload).hexdigest())


def vintage_grain(*, seed=0, strength=0.05, bypass=False):
    """Return canonical path-to-bytes documents for a vintage grain preset.

    Seed and strength use the film-grain contract's bounds. Bypass disables the
    effect, preserving it in the source stack while excluding it from execution.
    """
    if not isinstance(bypass, bool):
        raise ValueError('Bypass must be boolean.')
    effect = default_effect('film-grain', 'vintage-grain')
    effect['operation']['parameters'].update(seed=seed, strength=strength)
    effect['enabled'] = not bypass
    effect['metadata']['description'] = 'Vintage display grain; sample preview only.'
    validate_document(effect)
    # The digest namespaces independent immutable settings combinations. It is
    # not a chronological revision number and previous remains null.
    version = '1.0.' + str(int.from_bytes(sha256(canonical_bytes(effect)).digest(), 'big'))
    effect['version'] = version
    effect_bytes = canonical_bytes(validate_document(effect))
    metadata = dict(fixture=False, description='Vintage display grain; sample preview only.')
    common = dict(schema_version=1, version=version, registry_version='1.0.0', metadata=metadata)
    stack = dict(common, kind='cinematics3d-stack', id='vintage-stack', scope='shot',
                 effects=[_reference(_EFFECT, effect_bytes, effect)], parent=None, bypass=[])
    stack_bytes = canonical_bytes(validate_document(stack))
    preset = dict(common, kind='cinematics3d-preset', id='vintage-preset',
                  stack=_reference(_STACK, stack_bytes, stack), previous=None)
    documents = {_EFFECT: effect_bytes, _STACK: stack_bytes,
                 _PRESET: canonical_bytes(validate_document(preset))}
    Registry(list(documents.items()))
    return documents


def _vintage_parts(registry, reference):
    preset = registry.get(reference)
    if preset['kind'] != 'cinematics3d-preset' or preset['id'] != 'vintage-preset':
        raise ValueError('Expected the vintage preset.')
    stack = registry.get(preset['stack'])
    if stack['parent'] is not None or stack['bypass'] or len(stack['effects']) != 1:
        raise ValueError('Expected the vintage grain stack.')
    effect = registry.get(stack['effects'][0])
    if effect['id'] != 'vintage-grain' or effect['operation']['type'] != 'film-grain':
        raise ValueError('Expected the vintage grain effect.')
    return preset, stack, effect


def revise_vintage_grain(documents, previous, *, version, seed=None, strength=None, bypass=None):
    """Return a new byte closure and the exact reference to its new vintage preset.

    The caller supplies an advancing version and the exact prior preset reference.
    Settings left as None retain their prior values.
    """
    registry = Registry(list(documents.items()))
    preset, stack, effect = _vintage_parts(registry, previous)
    if bypass is not None and not isinstance(bypass, bool):
        raise ValueError('Bypass must be boolean.')
    parameters = effect['operation']['parameters']
    if seed is not None:
        parameters['seed'] = seed
    if strength is not None:
        parameters['strength'] = strength
    if bypass is not None:
        effect['enabled'] = not bypass

    effect['version'] = version
    effect_bytes = canonical_bytes(validate_document(effect))
    # Version strings can exceed filesystem component limits.
    revision_dir = 'vintage/revisions/' + sha256(version.encode('ascii')).hexdigest()
    effect_path = revision_dir + '/effect.json'
    stack_path = revision_dir + '/stack.json'
    preset_path = revision_dir + '/preset.json'

    stack.update(version=version, effects=[_reference(effect_path, effect_bytes, effect)])
    stack_bytes = canonical_bytes(validate_document(stack))
    preset.update(version=version, stack=_reference(stack_path, stack_bytes, stack), previous=previous)
    revisions = {effect_path: effect_bytes, stack_path: stack_bytes,
                 preset_path: canonical_bytes(validate_document(preset))}
    closure = registry.bytes()
    for existing in closure:
        for path in revisions:
            for old_dir, new_dir in zip(existing.split('/')[:-1], path.split('/')[:-1]):
                if old_dir.casefold() != new_dir.casefold():
                    break
                if old_dir != new_dir:
                    raise ValueError('Revision paths conflict with the closure.')
            old_folded, new_folded = existing.casefold(), path.casefold()
            if (old_folded == new_folded or old_folded.startswith(new_folded + '/') or
                    new_folded.startswith(old_folded + '/')):
                raise ValueError('Revision paths conflict with the closure.')
    closure.update(revisions)
    revised = Registry(list(closure.items()))
    return closure, revised.reference(preset['id'], version)


def preview(documents, image, frame, *, capabilities=None, preset_reference=None):
    """Validate the closure and preview samples using an exact preset reference.

    If no reference is given, select the standalone preset at its original path.
    Admission is a separate interpretation of caller-supplied backend claims;
    pixel processing here neither requires nor proves backend support.
    """
    registry = Registry(list(documents.items()))
    if preset_reference is None:
        raw_preset = decode_json(documents[_PRESET])
        preset_reference = registry.reference(raw_preset['id'], raw_preset['version'])
    preset, _, effect = _vintage_parts(registry, preset_reference)
    effects = registry.effective_stack(preset['stack'])
    # apply_grain validates input even for a disabled effect.
    pixels = apply_grain(image, effects[0] if effects else effect, frame)
    return dict(pixels=pixels, admission=admission(effects, capabilities),
                preview='straight display RGBA samples', rendered=False)
