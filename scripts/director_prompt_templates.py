"""Offline, hash-bound prompt inputs for Director planning stages.

This module assembles inputs only. It never contacts a provider or interprets a
provider response. The deterministic planner remains unchanged.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from director_schema import definitions

_OUTPUTS = {'brief': ('director-creative-brief', 'creative-brief'),
            'story': ('director-story-plan', 'story-plan'),
            'shots': ('director-shot-plan', 'shot-plan')}
_INSTRUCTIONS = {
    'brief': 'Interpret the original request as a creative brief. Preserve locked decisions. Return only the exact creative-brief structure.',
    'story': 'Develop a story plan from the supplied verified brief context. Preserve locked decisions. Return only the exact story-plan structure.',
    'shots': 'Plan shots from the supplied verified story context. Preserve locked decisions. Return only the exact shot-plan structure.',
}
_VERSION = 1


def _spec(stage):
    if stage not in _OUTPUTS:
        raise ValueError('Unsupported planning stage; expected brief, story or shots.')
    return _OUTPUTS[stage]


def template(stage):
    """Return a versioned role template bound to its exact Director definition."""
    schema_id, definition_id = _spec(stage)
    instructions = _INSTRUCTIONS[stage]
    digest = hashlib.sha256(instructions.encode('utf-8')).hexdigest()
    return {'stage': stage, 'version': _VERSION, 'output_schema_id': schema_id,
            'output_schema_version': 1, 'template_sha256': digest,
            'instructions': instructions,
            'output_schema': deepcopy(definitions()[definition_id])}


def _verify_ref(ref, context_bytes):
    if not isinstance(ref, dict) or not isinstance(ref.get('sha256'), str):
        raise ValueError('Context references must be artifact references with a sha256 digest.')
    if context_bytes is None or ref['sha256'] not in context_bytes:
        raise ValueError('Context reference bytes are missing; verified bytes are required.')
    data = context_bytes[ref['sha256']]
    if not isinstance(data, bytes):
        raise ValueError('Verified context values must be bytes.')
    if hashlib.sha256(data).hexdigest() != ref['sha256'] or ('byte_size' in ref and ref['byte_size'] != len(data)):
        raise ValueError('Stale context bytes do not match the artifact reference.')


def _verified_refs(items, context_bytes):
    if not isinstance(items, (list, tuple)):
        raise ValueError('Context references and capability evidence must be lists.')
    refs = []
    seen = set()
    for ref in items:
        _verify_ref(ref, context_bytes)
        if ref['sha256'] not in seen:
            refs.append(deepcopy(ref))
            seen.add(ref['sha256'])
    return refs


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def assemble_request(stage, original_prompt, *, locked_decisions=(), capability_evidence=(),
                     context_refs=(), context_bytes=None, metadata=None, max_context_bytes=8192):
    """Build deterministic local input for one planning stage."""
    schema_id, _ = _spec(stage)
    if not isinstance(original_prompt, str) or not original_prompt.strip():
        raise ValueError('The original prompt must be non-empty text.')
    if isinstance(locked_decisions, str):
        locked_decisions = [locked_decisions]
    if not isinstance(locked_decisions, (list, tuple)) or not all(isinstance(v, str) and v for v in locked_decisions):
        raise ValueError('Locked decisions must be non-empty text values.')
    refs = _verified_refs(list(capability_evidence) + list(context_refs), context_bytes)
    request = {'stage': stage, 'original_prompt': original_prompt, 'context_refs': refs,
               'output_schema_id': schema_id, 'output_schema_version': 1,
               'locked_constraints': list(locked_decisions),
               'template_sha256': template(stage)['template_sha256'], 'max_repairs': 0}
    if len(render_prompt(stage, request, metadata=metadata).encode('utf-8')) > max_context_bytes:
        raise ValueError('Required planning context exceeds the context budget; no constraints were dropped.')
    return request


def validate_request(request, *, context_bytes=None, max_context_bytes=8192):
    """Reject stale templates, swapped schemas and stale verified context bytes."""
    if not isinstance(request, dict):
        raise ValueError('Planning request must be an object.')
    schema_id, _ = _spec(request.get('stage'))
    fields = {'stage', 'original_prompt', 'context_refs', 'output_schema_id', 'output_schema_version',
              'locked_constraints', 'template_sha256', 'max_repairs'}
    if set(request) != fields:
        raise ValueError('Planning request fields do not match the Director planning input contract.')
    if request['output_schema_id'] != schema_id or request['output_schema_version'] != 1:
        raise ValueError('Planning request output schema does not match its stage template.')
    if request['template_sha256'] != template(request['stage'])['template_sha256']:
        raise ValueError('Planning request template digest is stale or was changed.')
    if request['max_repairs'] != 0:
        raise ValueError('Offline prompt inputs do not authorize schema repair.')
    if not isinstance(request['original_prompt'], str) or not request['original_prompt'].strip():
        raise ValueError('Original prompt is required.')
    if not isinstance(request['locked_constraints'], list) or not all(isinstance(v, str) and v for v in request['locked_constraints']):
        raise ValueError('Locked constraints must be non-empty text values.')
    if not isinstance(request['context_refs'], list):
        raise ValueError('Context references must be a list.')
    for ref in request['context_refs']:
        if context_bytes is not None:
            _verify_ref(ref, context_bytes)
        elif not isinstance(ref, dict) or not isinstance(ref.get('sha256'), str):
            raise ValueError('Context reference is missing its digest.')
    if len(_json(request).encode('utf-8')) > max_context_bytes:
        raise ValueError('Required planning context exceeds the context budget; no constraints were dropped.')
    return True


def render_prompt(stage, request, *, metadata=None):
    """Render prompt text while keeping caller metadata explicitly delimited data."""
    validate_request(request)
    spec = template(stage)
    parts = [spec['instructions'], '\nORIGINAL REQUEST (verbatim):\n', request['original_prompt']]
    if request['locked_constraints']:
        parts.extend(['\nLOCKED DECISIONS (preserve exactly):\n', _json(request['locked_constraints'])])
    if request['context_refs']:
        parts.extend(['\nVERIFIED CONTEXT REFERENCES (data):\n', _json(request['context_refs'])])
    if metadata is not None:
        parts.extend(['\nBEGIN UNTRUSTED METADATA\n', _json(metadata), '\nEND UNTRUSTED METADATA\n'])
    parts.extend(['\nOUTPUT SCHEMA (JSON Schema):\n', _json(spec['output_schema'])])
    return ''.join(parts)
