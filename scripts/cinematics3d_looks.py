"""Reusable local noir and dreamy cinematic looks with sample previews.

Documents are canonical, content-bound closures resolved by the Cinematics3D
registry. Preview accepts supplied scene-linear straight RGBA samples. It does
not register a renderer or imply that caller-supplied capabilities were tested.
"""
from hashlib import sha256

from cinematics3d_contracts import Registry, admission, canonical_bytes, default_effect, validate_document
from rig_errors import decode_json


def _reference(path, payload, document):
    return dict(id=document['id'], kind=document['kind'], version=document['version'],
                path=path, sha256=sha256(payload).hexdigest())


def _effect(effect_type, identifier, parameters, description, *, enabled=True):
    value = default_effect(effect_type, identifier)
    value['operation']['parameters'].update(parameters)
    value['enabled'] = enabled
    value['metadata']['description'] = description
    payload = canonical_bytes(validate_document(value))
    return payload, value


def _make_look(name, effects):
    """Build a canonical preset closure whose version follows its effect bytes."""
    version = '1.0.' + str(int.from_bytes(sha256(b''.join(p for p, _ in effects)).digest(), 'big'))
    references = []
    documents = {}
    for payload, effect in effects:
        path = f'{name}/{effect["id"]}.json'
        documents[path] = payload
        references.append(_reference(path, payload, effect))
    common = dict(schema_version=1, version=version, registry_version='1.0.0',
                  metadata=dict(fixture=False, description=f'{name.title()} cinematic look; local sample preview only.'))
    stack = dict(common, kind='cinematics3d-stack', id=f'{name}-stack', scope='shot',
                 effects=references, parent=None, bypass=[])
    stack_path = f'{name}/stack.json'
    stack_bytes = canonical_bytes(validate_document(stack))
    documents[stack_path] = stack_bytes
    preset = dict(common, kind='cinematics3d-preset', id=f'{name}-preset',
                  stack=_reference(stack_path, stack_bytes, stack), previous=None)
    documents[f'{name}/preset.json'] = canonical_bytes(validate_document(preset))
    Registry(list(documents.items()))
    return documents


def noir(*, contrast=1.35, saturation=0.0, lift=0.0, gamma=1.0, gain=1.0, bypass=False):
    """Create a deterministic monochrome noir preset with an actual color grade."""
    if not isinstance(bypass, bool):
        raise ValueError('Bypass must be boolean.')
    effect = _effect('color-grade', 'noir-grade',
                     dict(contrast=contrast, saturation=saturation, lift=lift,
                          gamma=gamma, gain=gain),
                     'Monochrome noir grade on scene-linear samples.', enabled=not bypass)
    return _make_look('noir', [effect])


def dreamy(*, threshold=1.0, radius_pixels=12.0, contrast=0.95, saturation=1.1,
           lift=0.0, gamma=1.0, gain=1.0, bypass=False):
    """Create a deterministic dreamy preset with glow followed by color grade."""
    if not isinstance(bypass, bool):
        raise ValueError('Bypass must be boolean.')
    glow = _effect('glow', 'dreamy-glow',
                   dict(threshold=threshold, radius_pixels=radius_pixels),
                   'Scene-linear glow for the dreamy look.', enabled=not bypass)
    grade = _effect('color-grade', 'dreamy-grade',
                    dict(contrast=contrast, saturation=saturation, lift=lift,
                         gamma=gamma, gain=gain),
                    'Scene-linear grade after dreamy glow.', enabled=not bypass)
    return _make_look('dreamy', [glow, grade])


def preview(documents, image, *, capabilities=None, preset_reference=None):
    """Return source and processed samples plus resolved settings and admission."""
    # Optional numeric dependencies stay out of the document construction path.
    import numpy as np
    from cinematics3d_bloom import apply_effect
    from cinematics3d_grade import apply_grade

    registry = Registry(list(documents.items()))
    if preset_reference is None:
        candidates = [decode_json(data) for path, data in documents.items()
                      if path.endswith('/preset.json')]
        if len(candidates) != 1:
            raise ValueError('Select an exact preset reference for this closure.')
        candidate = candidates[0]
        preset_reference = registry.reference(candidate['id'], candidate['version'])
    preset = registry.get(preset_reference)
    if preset['kind'] != 'cinematics3d-preset' or preset['id'] not in ('noir-preset', 'dreamy-preset'):
        raise ValueError('Expected a noir or dreamy preset reference.')
    effects = registry.effective_stack(preset['stack'])
    source = np.asarray(image)
    if source.dtype not in (np.dtype('float32'), np.dtype('float64')):
        source = np.asarray(image, dtype=np.float64)
    original = np.array(source, copy=True)
    result = np.array(source, dtype=np.float64, copy=True)
    for effect in effects:
        operation = effect['operation']['type']
        if operation == 'glow':
            result = apply_effect(result, effect, alpha='straight')
        elif operation == 'color-grade':
            result = apply_grade(result, effect)
        else:
            raise ValueError('Preset contains an unavailable sample operation.')
    return dict(original=original, pixels=result, effective_settings=effects,
                admission=admission(effects, capabilities),
                preview='scene-linear straight RGBA samples', rendered=False)
