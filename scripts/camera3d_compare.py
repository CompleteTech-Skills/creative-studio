"""Local, non-rendering side-by-side Scene3D camera framing comparisons."""
from __future__ import annotations

from html import escape
from pathlib import Path

from scene3d_contracts import require
from scene3d_evaluate import camera_matrices, evaluate_scene


def _corners(bounds):
    minimum, maximum = bounds['minimum'], bounds['maximum']
    return [[x, y, z] for x in (minimum[0], maximum[0])
            for y in (minimum[1], maximum[1]) for z in (minimum[2], maximum[2])]


def compare_cameras(project, scene, shot, frame, camera_ids, targets, render, *,
                    source_root=None, sheet_path=None):
    """Return approximate AABB framing measurements and a local SVG sheet.

    Scene evaluation happens once, so all views share the same animated state.
    Only the shot's authored camera receives its shot optical overrides. Bounds
    are projected as geometry and do not describe occlusion or rendered pixels.
    """
    from camera3d_math import project as project_point, project_bounds, world_to_camera

    require(isinstance(camera_ids, (list, tuple)) and 1 <= len(camera_ids) <= 16
            and all(isinstance(value, str) and value for value in camera_ids),
            'Camera comparison requires 1..16 camera IDs.')
    require(len(set(camera_ids)) == len(camera_ids), 'Camera IDs must be unique.')
    require(isinstance(targets, (list, tuple)) and 1 <= len(targets) <= 128
            and all(isinstance(value, str) and value for value in targets),
            'Camera comparison requires 1..128 target IDs.')
    require(len(set(targets)) == len(targets), 'Target IDs must be unique.')
    require(isinstance(render, dict), 'Camera comparison needs raster settings.')
    evaluation = evaluate_scene(project, scene, shot, frame, source_root=source_root)
    require(all(identifier in evaluation['nodes'] and
                evaluation['nodes'][identifier].get('type') == 'camera'
                for identifier in camera_ids), 'Every comparison ID must identify an evaluated camera.')
    require(all(identifier in evaluation['nodes'] for identifier in targets),
            'Every target must identify an evaluated scene node.')
    width, height = render.get('width'), render.get('height')
    measurements = {}
    for camera_id in camera_ids:
        view = dict(evaluation)
        view['camera'] = camera_id
        matrices = camera_matrices(view, render)
        camera_world = matrices['world_matrix']
        projection = matrices['projection_matrix']
        target_results = {}
        for target_id in targets:
            state = evaluation['nodes'][target_id]
            bounds = state.get('world_bounds') or state.get('own_world_bounds')
            if bounds is None:
                target_results[target_id] = dict(status='missing_geometry', projected_pixels=[],
                    bounds_pixels=None, clipped=False, near_plane_crossing=False,
                    offscreen=True, behind_lens=False)
                continue
            points = _corners(bounds)
            projected = [project_point(point, camera_world, projection, width, height) for point in points]
            pixels = [item['pixel'] for item in projected]
            depths = [-world_to_camera(point, camera_world)[2] for point in points]
            near = matrices['optics']['projection']['near_clip_m']
            far = matrices['optics']['projection']['far_clip_m']
            near_crossing = min(depths) < near and max(depths) >= near
            behind = max(depths) <= 0
            rect = project_bounds(bounds['minimum'], bounds['maximum'], camera_world,
                                  projection, width, height)
            offscreen = rect is None or behind or max(depths) < near or min(depths) > far
            clipped = (rect is not None and (min(depths) < near or max(depths) > far
                       or rect[0] <= 0 or rect[1] <= 0 or rect[2] >= width or rect[3] >= height))
            target_results[target_id] = dict(status='behind_lens' if behind else
                'offscreen' if offscreen else 'clipped' if clipped else 'visible',
                projected_pixels=pixels, bounds_pixels=rect, clipped=bool(clipped),
                near_plane_crossing=bool(near_crossing), offscreen=bool(offscreen),
                behind_lens=bool(behind))
        measurements[camera_id] = dict(camera_id=camera_id, width=width, height=height,
                                       targets=target_results)

    gap, heading, label_height = 24, 28, 22
    svg_width = len(camera_ids) * width + (len(camera_ids) + 1) * gap
    svg_height = heading + height + gap + len(targets) * label_height
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_width}" height="{svg_height}" viewBox="0 0 {svg_width} {svg_height}">',
              '<style>text{font:14px sans-serif}.guide{stroke:#888;stroke-dasharray:5 5}.frame{fill:#fff;stroke:#222}</style>',
              '<text x="12" y="18">Approximate target bounds; no occlusion or image rendering</text>']
    colors = ['#d33', '#1676c5', '#20864a', '#a34bb4', '#cb7b16']
    for index, camera_id in enumerate(camera_ids):
        ox = gap + index * (width + gap)
        oy = heading
        pieces.append(f'<text x="{ox}" y="18">{escape(camera_id)}</text>')
        pieces.append(f'<rect class="frame" x="{ox}" y="{oy}" width="{width}" height="{height}"/>')
        pieces.append(f'<path class="guide" d="M {ox+width/2} {oy} V {oy+height} M {ox} {oy+height/2} H {ox+width}"/>')
        for ti, target_id in enumerate(targets):
            item = measurements[camera_id]['targets'][target_id]
            rect = item['bounds_pixels']
            if rect:
                x, y, right, bottom = rect
                x1, y1 = max(0, min(width, x)), max(0, min(height, y))
                x2, y2 = max(0, min(width, right)), max(0, min(height, bottom))
                pieces.append(f'<rect x="{ox+x1}" y="{oy+y1}" width="{max(0,x2-x1)}" height="{max(0,y2-y1)}" fill="none" stroke="{colors[ti%len(colors)]}"/>')
            pieces.append(f'<text x="{ox}" y="{oy+height+gap+ti*label_height}">{escape(target_id)}: {escape(item["status"])}</text>')
    pieces.append('</svg>')
    sheet_svg = ''.join(pieces)
    if sheet_path is not None:
        Path(sheet_path).write_text(sheet_svg, encoding='utf-8')
    return dict(measurements=measurements, sheet_svg=sheet_svg)
