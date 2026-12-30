"""Read-only, bounded explanations of asset distribution restrictions.

This module reports recorded evidence and policy flags. It does not interpret a
license or decide whether an evidence document grants rights.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from rig_errors import RigError

MAX_ASSETS = 256


def _key(reference: dict[str, Any]) -> tuple[str, str, str]:
    return reference['id'], reference['version'], reference['sha256']


def _evidence(manifest: dict[str, Any], name: str) -> list[dict[str, str]]:
    return [dict(path=item['path'], sha256=item['sha256'])
            for item in manifest['provenance'].get(name, [])]


def explain_distribution(library: Any, references: Iterable[dict[str, Any]], use: str,
                         *, max_assets: int = MAX_ASSETS) -> dict[str, Any]:
    """Explain recorded blockers for exact refs and their retained provenance.

    Traversal includes dependencies, provenance parents, and style refs. Exact
    manifests and payloads are verified with the library's existing read APIs.
    """
    if not isinstance(use, str) or not use.strip():
        raise ValueError('use must be a nonempty string')
    if type(max_assets) is not int or not 1 <= max_assets <= MAX_ASSETS:
        raise ValueError(f'max_assets must be an integer from 1 to {MAX_ASSETS}')
    try:
        pending = list(references)
    except TypeError as exc:
        raise ValueError('references must be an iterable of exact AssetRef records') from exc
    if not pending:
        raise ValueError('at least one exact asset reference is required')

    pending.sort(key=_key, reverse=True)
    seen: set[tuple[str, str, str]] = set()
    sources: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    truncated = False
    while pending:
        reference = pending.pop()
        key = _key(reference)
        if key in seen:
            continue
        if len(seen) >= max_assets:
            truncated = True
            break
        seen.add(key)
        try:
            manifest = library.resolve(reference)
        except (RigError, KeyError, TypeError) as exc:
            source = {
                'reference': dict(id=reference.get('id'), version=reference.get('version'),
                                  sha256=reference.get('sha256')),
                'status': 'missing-evidence',
                'reasons': ['exact manifest or verified payload evidence could not be read'],
                'error_code': getattr(exc, 'report', {}).get('code', 'UNREADABLE'),
                'allowed_uses': [], 'distribution': None, 'license_evidence': [],
                'permission_evidence': [], 'uncertainty': [],
            }
            sources.append(source)
            findings.append(dict(status='missing-evidence', reference=source['reference'],
                                 reason=source['reasons'][0]))
            continue

        allowed = list(manifest['metadata'].get('allowed_uses', []))
        distribution = manifest['publication'].get('distribution')
        restricted = distribution == 'restricted'
        distribution_unassessed = distribution == 'not-evaluated'
        undeclared = use not in allowed
        license_refs = _evidence(manifest, 'license_evidence')
        permission_refs = _evidence(manifest, 'permissions')
        readable_permissions, missing_permissions = [], []
        for evidence in manifest['provenance'].get('permissions', []):
            item = dict(path=evidence['path'], sha256=evidence['sha256'])
            try:
                library.read_file(reference, evidence['path'])
                readable_permissions.append(item)
            except (RigError, KeyError, TypeError):
                missing_permissions.append(item)

        reasons = []
        if restricted:
            reasons.append('distribution is explicitly marked restricted')
        if undeclared:
            reasons.append('requested use is not declared in allowed_uses')
        if distribution_unassessed:
            reasons.append('distribution has not been evaluated')
        if not permission_refs or missing_permissions:
            reasons.append('permission evidence bytes are absent or unreadable')
        fixture = bool(manifest['provenance'].get('fixture', False))
        blocking_statuses = []
        if restricted:
            blocking_statuses.append('restricted')
        if undeclared:
            blocking_statuses.append('undeclared-use')
        if distribution_unassessed or not permission_refs or missing_permissions:
            blocking_statuses.append('missing-evidence')
        status = blocking_statuses[0] if blocking_statuses else 'recorded-no-blocker'
        source = {
            'reference': dict(id=reference['id'], version=reference['version'], sha256=reference['sha256']),
            'name': manifest['identity']['name'], 'status': status, 'reasons': reasons,
            'allowed_uses': allowed, 'distribution': distribution,
            'license': manifest['metadata'].get('license', ''),
            'license_evidence': license_refs, 'permission_evidence': readable_permissions,
            'missing_permission_evidence': missing_permissions,
            'uncertainty': list(manifest['provenance'].get('uncertainty', [])), 'fixture': fixture,
        }
        sources.append(source)
        for finding_status in blocking_statuses:
            findings.append(dict(status=finding_status, reference=source['reference'],
                                 reasons=[reason for reason in reasons
                                          if (finding_status == 'restricted' and 'restricted' in reason) or
                                          (finding_status == 'undeclared-use' and 'not declared' in reason) or
                                          (finding_status == 'missing-evidence' and
                                           ('permission evidence' in reason or 'not been evaluated' in reason))],
                                 allowed_uses=allowed, distribution=source['distribution'],
                                 license_evidence=license_refs,
                                 permission_evidence=readable_permissions + missing_permissions,
                                 uncertainty=source['uncertainty']))
        if fixture:
            findings.append(dict(status='fixture', reference=source['reference'],
                                 reasons=['provenance marks this asset as a fixture']))
        related = [item['target'] for item in manifest['dependencies']]
        related += list(manifest['provenance'].get('parents', []))
        related += list(manifest['metadata'].get('style_refs', []))
        pending.extend(related)
        pending.sort(key=_key, reverse=True)

    sources.sort(key=lambda item: (item['reference'].get('id') or '',
                                   item['reference'].get('version') or '',
                                   item['reference'].get('sha256') or ''))
    findings.sort(key=lambda item: (item['reference'].get('id') or '',
                                    item['reference'].get('version') or '',
                                    item['reference'].get('sha256') or '', item['status']))
    blockers = [item for item in findings if item['status'] != 'fixture']
    blocking_sources = []
    blocking_keys = set()
    for item in blockers:
        key = _key(item['reference'])
        if key not in blocking_keys:
            blocking_keys.add(key)
            blocking_sources.append(item['reference'])
    return {
        'schema_version': 1, 'use': use,
        'status': 'blocked' if blockers or truncated else 'no-recorded-blocker',
        'blocking_sources': blocking_sources,
        'findings': findings, 'sources': sources, 'truncated': truncated,
        'limits': {'max_assets': max_assets, 'visited_assets': len(seen)},
        'interpretation': 'Evidence references and recorded flags only; retained license or permission bytes are not a legal determination.',
    }
