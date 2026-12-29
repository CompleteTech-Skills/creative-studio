"""Versioned vintage grain documents and a display-sample preview.

The preview runs only the existing grain operation on supplied straight display
RGBA samples. It is not a renderer, backend capability probe, or look approval.
Each settings combination receives a deterministic content-derived version;
these independent versions do not assert an ordered preset revision history.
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


def preview(documents, image, frame, *, capabilities=None):
    """Validate the closure, resolve its stack, and preview supplied samples.

    Admission is a separate interpretation of caller-supplied backend claims;
    pixel processing here neither requires nor proves backend support.
    """
    registry = Registry(list(documents.items()))
    raw_preset = decode_json(documents[_PRESET])
    preset = registry.get(registry.reference(raw_preset['id'], raw_preset['version']))
    if preset['kind'] != 'cinematics3d-preset' or preset['id'] != 'vintage-preset':
        raise ValueError('Expected the vintage preset.')
    stack = registry.get(preset['stack'])
    if stack['parent'] is not None or stack['bypass'] or len(stack['effects']) != 1:
        raise ValueError('Expected the vintage grain stack.')
    effect = registry.get(stack['effects'][0])
    if effect['id'] != 'vintage-grain' or effect['operation']['type'] != 'film-grain':
        raise ValueError('Expected the vintage grain effect.')
    effects = registry.effective_stack(preset['stack'])
    # apply_grain validates input even for a disabled effect.
    pixels = apply_grain(image, effects[0] if effects else effect, frame)
    return dict(pixels=pixels, admission=admission(effects, capabilities),
                preview='straight display RGBA samples', rendered=False)
