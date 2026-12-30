"""Admit cinematic effects against caller supplied Render3D evidence.

This module checks evidence and request compatibility before scheduling. It does
not discover, initialize, select, or execute a backend.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cinematics3d_contracts
import render3d_contracts
from rig_errors import RigError, require


def _evidence_files(report, root):
    """Verify the exact local files named by a capabilities report."""
    base = Path(root).resolve(strict=True)
    verified = []
    diagnostics = []
    for item in report['evidence']:
        name = item['path']
        render3d_contracts.portable_name(name)
        path = base.joinpath(*name.split('/'))
        try:
            resolved = path.resolve(strict=True)
            require(resolved.is_relative_to(base), 'RENDER3D_EVIDENCE_PATH',
                    'Evidence must stay inside the supplied evidence root.')
            with render3d_contracts.open_regular(resolved, render3d_contracts.MAX_FILE_BYTES) as stream:
                payload = stream.read(render3d_contracts.MAX_FILE_BYTES + 1)
        except (OSError, ValueError, RigError):
            verified.append(dict(path=name, bytes=None, sha256=None, verified=False))
            diagnostics.append(dict(code='evidence-file', path=name, message='Could not read a regular evidence file under the supplied root.'))
            continue
        if len(payload) != item['bytes']:
            verified.append(dict(path=name, bytes=len(payload), sha256=None, verified=False))
            diagnostics.append(dict(code='evidence-size', path=name, message='Evidence file size does not match the report.'))
            continue
        digest = hashlib.sha256(payload).hexdigest()
        digest_ok = digest == item['sha256']
        verified.append(dict(path=name, bytes=len(payload), sha256=digest, verified=digest_ok))
        if not digest_ok:
            diagnostics.append(dict(code='evidence-hash', path=name, message='Evidence file digest does not match the report.'))
    return verified, diagnostics


def admit(request, report, evidence_root):
    """Check a native request and effect stack against a supplied capability report.

    ``request`` contains ``render_request`` (a Render3D RenderRequest) and
    ``effects`` (cinematics3d-effect documents). A capabilities report is only a
    caller claim; exact evidence bytes are verified, but their truth or origin is
    not independently attested.
    """
    require(isinstance(request, dict) and set(request) == {'render_request', 'effects', 'backend'},
            'CINEMATICS_BACKEND_REQUEST', 'Expected a Render3D request and cinematic effects.')
    native_request = render3d_contracts.validate(request['render_request'], 'RenderRequest')
    report = render3d_contracts.validate(report, 'BackendCapabilities')
    effects = request['effects']
    require(isinstance(effects, list) and len(effects) <= 128,
            'CINEMATICS_LIMIT', 'Expected at most 128 cinematic effects.')
    for effect in effects:
        valid = cinematics3d_contracts.validate_document(effect)
        require(valid['kind'] == 'cinematics3d-effect', 'CINEMATICS_KIND', 'Expected cinematic effect documents.')

    expected_backend = request['backend']
    require(isinstance(expected_backend, dict), 'CINEMATICS_BACKEND_REQUEST', 'Expected backend identity.')
    render3d_contracts.validate(expected_backend, 'BackendIdentity')
    verified, evidence_diagnostics = _evidence_files(report, evidence_root)
    settings = native_request['settings']
    requested_engine = settings['engine']
    backend = report['backend']
    backend_match = backend is not None and expected_backend == backend and backend['engine'] == requested_engine
    engine_available = requested_engine in report['engines']
    discovery_ready = report['discovery'] == 'available'
    initialization_ready = report['initialization'] == 'passed'
    execution_ready = report['execution'] == 'passed'
    base_ready = (backend_match and engine_available and discovery_ready and initialization_ready
                  and execution_ready and bool(verified) and all(item['verified'] for item in verified))

    registry = cinematics3d_contracts.effect_registry()
    reported_features = set(report['features'])
    matched_capabilities = {}
    for effect in effects:
        effect_type = effect['operation']['type']
        feature = registry[effect_type]['backend_feature']
        matched_capabilities[effect_type] = (
            'supported' if base_ready and feature in reported_features else 'unavailable')
    cinematic_admission = cinematics3d_contracts.admission(effects, matched_capabilities)
    output_passes = set(settings['output']['passes'])
    rows = []
    for effect, admitted_row in zip(effects, cinematic_admission['effects']):
        effect_type = effect['operation']['type']
        definition = registry[effect_type]
        feature = definition['backend_feature']
        enabled = effect['enabled']
        feature_match = feature in reported_features
        required = list(definition['required_passes'])
        missing = [name for name in required if name not in output_passes]
        incompatibilities = []
        # Render3D names pass inventories, while Cinematics3D specifies their
        # units and meaning. A named depth pass alone cannot prove parity.
        if 'depth' in required and 'depth' in output_passes:
            incompatibilities.append(dict(pass_name='depth', expected='euclidean-camera-distance in meters',
                                          established=False, reason='Render3D request does not declare depth semantics.'))
        row_admitted = (not enabled or (admitted_row['admitted'] and not missing and not incompatibilities))
        rows.append(dict(id=effect['id'], effect=effect_type, enabled=enabled,
                         backend_feature=feature, feature_match=feature_match,
                         required_passes=required, requested_passes=sorted(output_passes),
                         missing_passes=missing, incompatible_semantics=incompatibilities,
                         admitted=row_admitted, executed=False))

    return dict(admitted=all(row['admitted'] for row in rows), executed=False,
                backend=dict(identity=backend, identity_match=backend_match,
                             requested_engine=requested_engine, engine_available=engine_available),
                stages=dict(discovery=report['discovery'], initialization=report['initialization'],
                            execution=report['execution'], evidence_verified=bool(verified)),
                evidence=verified, diagnostics=evidence_diagnostics, effects=rows,
                evidence_limit='Caller-supplied report and evidence are checked for shape, local size, and digest; provenance and truth are not independently attested.')
