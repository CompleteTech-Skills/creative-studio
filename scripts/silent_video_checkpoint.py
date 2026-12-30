"""Identity-bound lifecycle checkpoints for silent video jobs.

This module records decisions for recovery. It deliberately does not schedule
subprocesses or publish output files.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from extract_strip_frames import atomic_json
from silent_video import PROFILES, validate_request, validate_source

SCHEMA_VERSION = 1
KIND = 'silent-video-checkpoint'
STATUSES = frozenset({'queued', 'validating', 'preparing', 'encoding', 'verifying',
                      'finalizing', 'completed', 'failed', 'interrupted',
                      'cancelled', 'blocked', 'stale'})
_NEXT = {
    'queued': {'validating', 'cancelled', 'blocked', 'stale', 'failed'},
    'validating': {'preparing', 'blocked', 'stale', 'failed', 'cancelled', 'interrupted'},
    'preparing': {'encoding', 'blocked', 'stale', 'failed', 'cancelled', 'interrupted'},
    'encoding': {'verifying', 'blocked', 'stale', 'failed', 'cancelled', 'interrupted'},
    'verifying': {'finalizing', 'blocked', 'stale', 'failed', 'cancelled', 'interrupted'},
    'finalizing': {'completed', 'blocked', 'stale', 'failed', 'cancelled', 'interrupted'},
    'interrupted': {'validating', 'blocked', 'stale', 'cancelled'},
    'failed': {'validating', 'cancelled'},
    'cancelled': set(), 'blocked': {'validating'}, 'stale': set(), 'completed': set(),
}


def _hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def identity_for(request, source=None, *, render_identity=None,
                 timeline_identity=None, encoder_evidence=None):
    """Build a deterministic identity from validated media inputs and evidence.

    Frame records remain in their supplied order: reordering is a different job.
    Encoder evidence must include the observed version output, not a requested
    version string or capability expectation.
    """
    validate_request(request)
    source = request['source'] if source is None else source
    validate_source(source)
    if source != request['source']:
        raise ValueError('source differs from validated request source')
    if not isinstance(encoder_evidence, dict):
        raise ValueError('actual encoder version evidence is required')
    version = encoder_evidence.get('version_output')
    if not isinstance(version, str) or not version.strip():
        raise ValueError('encoder evidence must include observed version_output')
    frames = source.get('frames')
    if not isinstance(frames, list) or not frames:
        raise ValueError('validated source must contain ordered frames')
    ordered_frames = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict) or frame.get('index') != index:
            raise ValueError('frame inventory must be contiguous and ordered')
        digest = frame.get('sha256')
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('frame inventory requires lowercase SHA-256 hashes')
        ordered_frames.append({'index': index, 'sha256': digest})
    components = {
        'request_sha256': _hash(request),
        'source_manifest_sha256': _hash(source),
        'frames': ordered_frames,
        'render_identity': copy.deepcopy(render_identity),
        'timeline_identity': copy.deepcopy(timeline_identity),
        'profile': request['profile'],
        'profile_settings': copy.deepcopy(PROFILES[request['profile']]),
        'profile_settings_sha256': _hash(PROFILES[request['profile']]),
        'encoder_evidence': copy.deepcopy(encoder_evidence),
    }
    if render_identity is None or timeline_identity is None:
        raise ValueError('render and timeline identities are required')
    return {'components': components, 'identity_sha256': _hash(components)}


def new_checkpoint(identity, status='queued'):
    _validate_identity(identity)
    if status not in STATUSES:
        raise ValueError('unknown checkpoint status')
    return {'schema_version': SCHEMA_VERSION, 'kind': KIND,
            'identity': copy.deepcopy(identity), 'status': status,
            'error': '', 'artifact_sha256': ''}


def transition(checkpoint, status, *, error='', artifact_sha256=''):
    _validate_checkpoint(checkpoint)
    previous = checkpoint['status']
    if status not in _NEXT.get(previous, set()):
        raise ValueError('invalid checkpoint transition: {} to {}'.format(previous, status))
    _validate_lifecycle_fields(status, error, artifact_sha256)
    result = copy.deepcopy(checkpoint)
    result.update(status=status, error=error, artifact_sha256=artifact_sha256)
    return result


def save_checkpoint(path, checkpoint):
    """Atomically replace a checkpoint, preserving the previous one on failure."""
    _validate_checkpoint(checkpoint)
    atomic_json(Path(path), checkpoint)
    return checkpoint


def _validate_identity(identity):
    if not isinstance(identity, dict) or set(identity) != {'components', 'identity_sha256'}:
        raise ValueError('malformed checkpoint identity')
    if identity.get('identity_sha256') != _hash(identity.get('components')):
        raise ValueError('checkpoint identity hash mismatch')
    c = identity['components']
    required = {'request_sha256', 'source_manifest_sha256', 'frames', 'render_identity',
                'timeline_identity', 'profile', 'profile_settings',
                'profile_settings_sha256', 'encoder_evidence'}
    if not isinstance(c, dict) or set(c) != required:
        raise ValueError('malformed checkpoint identity components')
    for name in ('request_sha256', 'source_manifest_sha256', 'profile_settings_sha256'):
        digest = c[name]
        if (not isinstance(digest, str) or len(digest) != 64 or
                any(char not in '0123456789abcdef' for char in digest)):
            raise ValueError('malformed checkpoint identity digest')
    if (not isinstance(c['profile'], str) or c['profile'] not in PROFILES or
            c['profile_settings'] != PROFILES[c['profile']] or
            c['profile_settings_sha256'] != _hash(c['profile_settings'])):
        raise ValueError('malformed checkpoint profile settings')
    evidence = c['encoder_evidence']
    if (not isinstance(evidence, dict) or not isinstance(evidence.get('version_output'), str)
            or not evidence['version_output'].strip()):
        raise ValueError('malformed checkpoint encoder evidence')
    if not isinstance(c['frames'], list) or not c['frames']:
        raise ValueError('malformed checkpoint frame inventory')
    for index, frame in enumerate(c['frames']):
        if not isinstance(frame, dict) or set(frame) != {'index', 'sha256'}:
            raise ValueError('malformed checkpoint frame inventory')
        digest = frame['sha256']
        if (type(frame['index']) is not int or frame['index'] != index or
                not isinstance(digest, str) or len(digest) != 64 or
                any(char not in '0123456789abcdef' for char in digest)):
            raise ValueError('malformed checkpoint frame inventory')
    try:
        _hash({key: c[key] for key in ('render_identity', 'timeline_identity')})
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError('malformed checkpoint render or timeline identity') from exc


def _validate_checkpoint(value):
    if not isinstance(value, dict) or set(value) != {'schema_version', 'kind', 'identity', 'status', 'error', 'artifact_sha256'}:
        raise ValueError('malformed checkpoint record')
    if (type(value['schema_version']) is not int or value['schema_version'] != SCHEMA_VERSION or
            value['kind'] != KIND or value['status'] not in STATUSES):
        raise ValueError('unsupported or malformed checkpoint record')
    _validate_lifecycle_fields(value['status'], value['error'], value['artifact_sha256'])
    _validate_identity(value['identity'])


def _validate_lifecycle_fields(status, error, artifact_sha256):
    """Apply the same lifecycle field rules to writes and persisted records."""
    if not isinstance(error, str) or len(error) > 4096:
        raise ValueError('checkpoint error must be a string of at most 4096 characters')
    if not isinstance(artifact_sha256, str):
        raise ValueError('malformed checkpoint artifact hash')
    if artifact_sha256 and (len(artifact_sha256) != 64 or
                            any(char not in '0123456789abcdef' for char in artifact_sha256)):
        raise ValueError('artifact_sha256 must be a lowercase SHA-256 digest')
    if status == 'completed' and not artifact_sha256:
        raise ValueError('completion requires an artifact hash')
    if status != 'completed' and artifact_sha256:
        raise ValueError('only completion may record an artifact hash')


def inspect_checkpoint(path, current_identity, *, artifact_path=None,
                       receipt_validator=None, blocked_reason=None):
    """Classify persisted work; completed artifacts always require receipt revalidation."""
    try:
        value = json.loads(Path(path).read_text(encoding='utf-8'))
        _validate_checkpoint(value)
        _validate_identity(current_identity)
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return {'decision': 'invalid', 'checkpoint': None, 'append_partial_movie': False,
                'reason': str(exc)}
    if blocked_reason:
        return {'decision': 'blocked', 'checkpoint': value, 'append_partial_movie': False,
                'reason': str(blocked_reason)}
    if value['identity']['identity_sha256'] != current_identity['identity_sha256']:
        return {'decision': 'stale', 'checkpoint': value, 'append_partial_movie': False,
                'reason': 'checkpoint inputs or execution identity changed'}
    status = value['status']
    if status == 'completed':
        valid = False
        if artifact_path is not None and callable(receipt_validator):
            try:
                valid = bool(receipt_validator(artifact_path, value['artifact_sha256']))
            except Exception:
                valid = False
        return {'decision': 'completed' if valid else 'revalidate-completion',
                'checkpoint': value, 'append_partial_movie': False,
                'reason': 'artifact receipt revalidated' if valid else 'completion flag is not proof; revalidate artifact receipt'}
    if status in {'stale', 'blocked', 'failed', 'cancelled'}:
        decision = status
    elif status in {'encoding', 'verifying', 'finalizing', 'interrupted'}:
        decision = 'interrupted'
    else:
        decision = 'resume'
    return {'decision': decision, 'checkpoint': value, 'append_partial_movie': False,
            'reason': value.get('error') or 'resume from a safe stage; partial movie is not appendable'}
