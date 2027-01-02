"""Read-only lookup of previously verified Render3D frame artifacts."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from render3d_contracts import Render3DError, make_frame_spec


def lookup_frame(request, index, snapshot_path, cache_root, cached_result, expected_backend):
    """Return whether a cached result can satisfy one request frame.

    `cached_result` is a record with `frame_spec` and `result` members. The
    former is the complete FrameSpec recorded when the result was produced;
    the latter is the RenderResult document accepted by the independent
    verifier. The function never copies, publishes or modifies cached files.
    """
    if not isinstance(request, dict):
        return _miss('Current request is not a Render3D request document.')
    if request.get('cache_policy') == 'refresh':
        return _miss('Request cache policy is refresh; cached frames are ineligible.')
    if not isinstance(cached_result, dict):
        return _miss('No cached result record is available.')

    try:
        expected = make_frame_spec(request, index, snapshot_path)
    except Render3DError as exc:
        return _miss(f'Could not derive the current frame identity: {exc.report.get("message", "snapshot or request is invalid")}')

    recorded = cached_result.get('frame_spec')
    if not isinstance(recorded, dict):
        return _miss('Cached result has no recorded FrameSpec.')
    if recorded != expected:
        fields = [name for name in expected if recorded.get(name) != expected[name]]
        return _miss('Cached frame identity differs in: ' + ', '.join(fields or ['frame specification']) + '.')

    result = cached_result.get('result')
    if not isinstance(result, dict):
        return _miss('Cached result document is missing.')
    if result.get('backend') != expected_backend:
        return _miss('Cached backend evidence does not match the observed backend identity.')
    if result.get('verification', {}).get('status') != 'passed':
        return _miss('Cached result does not have passed independent verification evidence.')

    try:
        from render3d_verify import RenderArtifactVerifier
        report = RenderArtifactVerifier(Path(snapshot_path).parent, expected_backend).verify(
            request, deepcopy(result), cache_root)
    except Render3DError as exc:
        category = exc.report.get('category', 'verification-failed')
        detail = exc.report.get('message', 'Cached output did not pass verification.')
        return _miss(f'Cached output verification failed ({category}): {detail}')

    files = [item for item in report['images'] if item['frame'] == index]
    wanted = request['settings']['output']['passes']
    if {item['pass_name'] for item in files} != set(wanted):
        return _miss('Verified cache does not contain every requested pass for this frame.')
    return dict(eligible=True, files=files, reasons=[], frame_spec=expected)


def _miss(reason):
    return dict(eligible=False, files=[], reasons=[reason], frame_spec=None)
