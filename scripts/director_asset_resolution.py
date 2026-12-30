"""Read-only local assessment of Director asset candidates via AssetLibrary."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json

import director_contracts


class ResolutionError(ValueError):
    """Invalid local request or pinned registry input."""


def _stable(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


class AssetResolver:
    """Assess a validated request using verified local AssetLibrary reads.

    Snapshot shape: ``{'schema_version': 1, 'reference': ArtifactRef,
    'candidates': [{'artifact': ArtifactRef, 'reference': AssetRef}]}``.
    ``spec_documents`` maps each request ArtifactRef (canonical JSON key) to its
    validated full Director asset specification.
    """
    def __init__(self, library, snapshot):
        if (not isinstance(snapshot, dict) or snapshot.get('schema_version') != 1 or
                not isinstance(snapshot.get('reference'), dict) or
                not isinstance(snapshot.get('candidates'), list)):
            raise ResolutionError('Malformed pinned registry snapshot.')
        self.library = library
        self.snapshot = deepcopy(snapshot)
        for item in self.snapshot['candidates']:
            if (not isinstance(item, dict) or not isinstance(item.get('artifact'), dict) or
                    not isinstance(item.get('reference'), dict) or
                    not all(k in item['reference'] for k in ('id', 'version', 'sha256'))):
                raise ResolutionError('Malformed candidate mapping.')
        self.snapshot['candidates'].sort(key=lambda x: (_stable(x['artifact']),
            x['artifact'].get('sha256', ''), x['artifact'].get('kind', ''),
            x['reference']['id'], x['reference']['version'], x['reference']['sha256']))

    def resolve(self, request, spec_documents):
        """Validate and resolve a complete AssetResolver.resolve request."""
        director_contracts.validate_method_request('AssetResolver.resolve', request)
        data = request['input']
        if _stable(data['registry_snapshot']) != _stable(self.snapshot['reference']):
            raise ResolutionError('Request registry snapshot reference does not match pinned snapshot.')
        if not isinstance(spec_documents, dict):
            raise ResolutionError('spec_documents must map exact request references to documents.')
        docs = {}
        for key, document in spec_documents.items():
            if not isinstance(key, str):
                raise ResolutionError('Specification documents must use canonical reference keys.')
            director_contracts.validate_document(document)
            if document.get('kind') != 'director-asset-spec':
                raise ResolutionError('A supplied document is not an asset specification.')
            docs[key] = document
        req_refs = data['specs']
        if len({_stable(r) for r in req_refs}) != len(req_refs):
            raise ResolutionError('Duplicate specification references in request.')
        if {_stable(r) for r in req_refs} != set(docs):
            raise ResolutionError('Specification documents do not exactly cover request references.')
        requirements = [self._one(ref, docs[_stable(ref)], data['license_policy'])
                        for ref in sorted(req_refs, key=_stable)]
        plan = {'requirements': requirements}
        result = {'schema_version': 1, 'kind': 'director-result', 'method': 'AssetResolver.resolve',
                  'status': 'succeeded', 'operation_id': request['context']['idempotency_key'],
                  'input_digest': director_contracts.object_hash(request), 'value': plan,
                  'artifacts': [], 'diagnostics': [],
                  'usage': {'classification': 'unavailable', 'provider_calls': {'value': None, 'explanation': 'Not measured.'},
                            'input_tokens': {'value': None, 'explanation': 'Not measured.'},
                            'output_tokens': {'value': None, 'explanation': 'Not measured.'},
                            'cpu_seconds': {'value': None, 'explanation': 'Not measured.'},
                            'gpu_seconds': {'value': None, 'explanation': 'Not measured.'},
                            'storage_bytes': {'value': None, 'explanation': 'Not measured.'},
                            'amount': {'value': None, 'explanation': 'Not measured.'},
                            'currency': None, 'measurement_source': 'Local read-only assessment; usage not measured.'},
                  'provenance_receipts': []}
        director_contracts.validate_method_result('AssetResolver.resolve', result, request)
        return plan

    def _one(self, spec_ref, spec, license_policy):
        spec_candidates = {_stable(ref) for ref in spec['candidates']}
        candidates = [x for x in self.snapshot['candidates'] if _stable(x['artifact']) in spec_candidates]
        reasons = []
        disposition = 'missing'
        usable = []
        compatible = False
        inaccessible = False
        for item in candidates:
            try:
                manifest = self.library.resolve(item['reference'])
            except Exception:
                reasons.append('candidate-bytes-unavailable')
                inaccessible = True
                continue
            record = next((entry for entry in manifest.get('files', [])
                           if entry.get('path') == item['artifact'].get('path')), None)
            if (record is None or record.get('sha256') != item['artifact'].get('sha256') or
                    record.get('bytes') != item['artifact'].get('byte_size')):
                reasons.append('candidate-artifact-mismatch')
                inaccessible = True
                continue
            try:
                payload = self.library.read_file(item['reference'], item['artifact']['path'])
            except Exception:
                reasons.append('candidate-bytes-unavailable')
                inaccessible = True
                continue
            if len(payload) != item['artifact']['byte_size'] or hashlib.sha256(payload).hexdigest() != item['artifact']['sha256']:
                reasons.append('candidate-artifact-mismatch')
                inaccessible = True
                continue
            metadata, compatibility = manifest.get('metadata', {}), manifest.get('compatibility', {})
            publication = manifest.get('publication', {})
            identity, provenance = manifest.get('identity', {}), manifest.get('provenance', {})
            failed = []
            if not (identity.get('id') in (spec['logical_id'], spec['id']) or identity.get('logical_id') == spec['logical_id']):
                failed.append('identity-mismatch')
            if spec['formats'] and not set(spec['formats']) <= set(compatibility.get('formats', [])):
                failed.append('format-mismatch')
            if compatibility.get('unit_scale', spec['scale_meters']) != spec['scale_meters']:
                failed.append('unit-mismatch')
            supported_capabilities = set(metadata.get('capabilities', [])) | set(compatibility.get('consumer_capabilities', []))
            if not set(spec['capabilities']) <= supported_capabilities:
                failed.append('capability-mismatch')
            license_text = str(metadata.get('license', ''))
            if not license_text or (spec['licensing'].casefold() not in license_text.casefold() and
                    spec['licensing'].casefold() not in {str(x).casefold() for x in metadata.get('allowed_uses', [])}):
                failed.append('licensing-mismatch')
            if license_policy and license_policy.casefold() not in {str(x).casefold()
                                                                    for x in metadata.get('allowed_uses', [])}:
                failed.append('prohibited-use')
            distribution_use = any(token in license_policy.casefold()
                                   for token in ('redistribut', 'distribut', 'publish'))
            if distribution_use and publication.get('distribution') != 'permitted':
                failed.append('distribution-not-cleared')
            if not (provenance.get('method') and provenance.get('origin') and provenance.get('sources')):
                failed.append('provenance-missing')
            if bool(item['artifact'].get('fixture')) != bool(provenance.get('fixture')):
                failed.append('fixture-status-mismatch')
            if failed:
                reasons.extend(failed)
                continue
            compatible = True
            usable.append(item['artifact'])
            # Metadata declares unreviewed. No status authorizes use or approval.
            reasons.append('review-required:metadata-unreviewed')
            if item['artifact'].get('fixture') or provenance.get('fixture'):
                reasons.append('fixture-candidate')
        if compatible:
            disposition = 'unreviewed'
        elif candidates and inaccessible and not any(reason not in ('candidate-bytes-unavailable', 'candidate-artifact-mismatch')
                                                        for reason in reasons):
            disposition = 'unavailable'
        elif candidates:
            disposition = 'incompatible'
        if not candidates:
            reasons.append('no-pinned-local-candidate')
        return {'spec': deepcopy(spec_ref), 'disposition': disposition,
                'candidates': deepcopy(usable if disposition == 'unreviewed' else [x['artifact'] for x in candidates]),
                'reasons': sorted(set(reasons)), 'conversions': [], 'capabilities': [],
                'budget': {'max_provider_calls': 0, 'max_cpu_seconds': 0, 'max_gpu_seconds': 0,
                           'max_storage_bytes': 0, 'max_memory_bytes': 0, 'currency': None,
                           'max_amount': None, 'policy_ref': None}}
