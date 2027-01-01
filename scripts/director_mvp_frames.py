"""Admit two independently verified Director shots to silent video.

This is an offline request builder. It does not render, encode, or approve images.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

from render3d_contracts import frame_times, object_hash, require, validate
from silent_video import build_source, make_request


def build_director_mvp_request(shots, image_root):
    """Build the five-second silent H.264 request from two verified shot reports.

    Each shot mapping contains ``request``, ``report``,
    ``expected_snapshot_sha256``, ``expected_backend`` and ``inventory``.
    Inventory maps each request-local frame index to its PNG path relative to
    ``image_root``. Both reports cover [0, 60) at 24 fps, and are concatenated
    in the supplied shot order into presentation frames [0, 120).
    """
    require(isinstance(shots, (list, tuple)) and len(shots) == 2,
            'invalid-input', 'Director MVP admission requires exactly two ordered shots.')
    root = Path(image_root)
    ordered_paths = []
    expected_rate = {'numerator': 24, 'denominator': 1}
    expected_indices = list(range(60))
    admitted_images = []

    for item in shots:
        require(isinstance(item, dict), 'invalid-input', 'Each shot admission must be an object.')
        required = {'request', 'report', 'expected_snapshot_sha256', 'expected_backend', 'inventory'}
        require(required <= item.keys(), 'invalid-input', 'Shot admission is missing expected evidence.')
        request = validate(item['request'], 'RenderRequest')
        report = item['report']
        require(isinstance(report, dict) and report.get('kind') == 'render3d-verification'
                and report.get('status') == 'passed',
                'verification-failed', 'Shot must have a passed independent Render3D verification report.')
        require(request['fps'] == expected_rate
                and request['frame_range'] == {'start': 0, 'end': 60},
                'invalid-input', 'Each shot request must cover 60 frames at 24 fps.')
        settings = request['settings']
        require(settings['resolution'] == [640, 360]
                and settings['output']['format'] == 'png'
                and settings['output']['passes'] == ['combined']
                and settings['output']['alpha'] == 'opaque',
                'unsupported-feature', 'MVP shots require opaque 640 by 360 combined PNG output.')

        expected_snapshot = item['expected_snapshot_sha256']
        expected_settings = object_hash(settings)
        require(request['snapshot']['sha256'] == expected_snapshot
                and report.get('snapshot_sha256') == expected_snapshot,
                'stale-asset', 'Shot request or verification report differs from expected snapshot identity.')
        require(report.get('request_sha256') == object_hash(request)
                and report.get('settings_sha256') == expected_settings,
                'stale-asset', 'Verification report is bound to a different request or settings.')
        require(report.get('backend') == item['expected_backend'],
                'verification-failed', 'Verification report backend differs from expected backend identity.')

        inventory = item['inventory']
        require(isinstance(inventory, dict) and set(inventory) == set(expected_indices),
                'incomplete-output', 'Local PNG inventory must have each frame index exactly once.')
        images = report.get('images')
        require(isinstance(images, list) and len(images) == 60
                and report.get('decoded_frames') == 60 and report.get('decoded_images') == 60,
                'incomplete-output', 'Verification report must contain exactly 60 decoded images.')
        combined = {}
        for image in images:
            require(isinstance(image, dict) and image.get('pass_name') == 'combined',
                    'unsupported-feature', 'MVP verification reports may contain combined images only.')
            index = image.get('frame')
            require(type(index) is int and index not in combined,
                    'invalid-input', 'Duplicate or invalid combined image index.')
            combined[index] = image
        require(set(combined) == set(expected_indices), 'incomplete-output',
                'Report must identify exactly 60 combined images.')

        for local_index in expected_indices:
            presentation, _source = frame_times(request, local_index)
            image = combined[local_index]
            require(presentation == Fraction(local_index, 24)
                    and image.get('presentation_time') == {
                        'numerator': presentation.numerator,
                        'denominator': presentation.denominator},
                    'invalid-input', 'Report frame timing differs from the exact 24 fps MVP clock.')
            path = inventory[local_index]
            require(image.get('path') == path,
                    'stale-asset', 'Local PNG inventory path differs from verified combined image.')
            require(image.get('resolution') == [640, 360] and image.get('format') == 'png'
                    and image.get('pass_name') == 'combined',
                    'unsupported-feature', 'Verified combined image does not match MVP PNG dimensions.')
            ordered_paths.append(path)
            admitted_images.append(image)

    source = build_source(root, ordered_paths, expected_rate)
    require(source['width'] == 640 and source['height'] == 360 and len(source['frames']) == 120,
            'verification-failed', 'Admitted source must contain 120 opaque 640 by 360 PNGs.')
    for admitted, report_image in zip(source['frames'], admitted_images):
        require(admitted['bytes'] == report_image['bytes']
                and admitted['sha256'] == report_image['sha256'],
                'stale-asset', 'Local PNG bytes differ from independently verified report.')
    return make_request(source, profile='h264-mp4')
