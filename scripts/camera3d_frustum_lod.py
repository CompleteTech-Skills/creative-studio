"""Select per-frame screen-space LODs from evaluated Scene3D world AABBs.

The camera and render are Camera3D optics/render documents, world is the
camera's evaluated rigid world matrix, and bounds maps node IDs to Scene3D
``minimum``/``maximum`` world-space boxes. Call again for each evaluated frame.
Visibility describes frustum intersection only; it does not imply rendered
visibility or occlusion. Shadow-only objects are retained without a mesh LOD
selection. No scene loading, mesh processing or renderer integration occurs.
"""
from collections.abc import Mapping, Set
import math

import camera3d_math

# project_bounds solves a bounded set of plane intersections for every box.
MAX_BATCH_SIZE = 256


def select_frame(optics, render, world, bounds, *, shadow_casters=frozenset()):
    """Return decisions in sorted node-ID order, with height in raster pixels.

    ``shadow_casters`` is a set of node IDs to retain when outside the frustum.
    Visible nodes use LOD0 at >=256 px, LOD1 at >=64 px, otherwise LOD2,
    allowing a few raster-height floating-point units at each threshold.
    Invisible nodes report zero height and either ``culled`` or ``shadow-only``.
    """
    if not isinstance(bounds, Mapping) or len(bounds) > MAX_BATCH_SIZE:
        raise ValueError('camera3d LOD bounds must be a mapping of at most 256 nodes')
    if any(not isinstance(key, str) or not key for key in bounds):
        raise ValueError('camera3d LOD node IDs must be nonempty strings')
    if not isinstance(shadow_casters, Set) or not shadow_casters <= bounds.keys():
        raise ValueError('camera3d LOD shadow casters must be a set of supplied node IDs')
    projection = camera3d_math.projection_matrix(optics, render)
    tolerance = 4 * math.ulp(float(render['height']))
    decisions = {}
    for node in sorted(bounds):
        box = bounds[node]
        if not isinstance(box, Mapping) or set(box) != {'minimum', 'maximum'}:
            raise ValueError('camera3d LOD requires minimum and maximum world bounds')
        rect = camera3d_math.project_bounds(box['minimum'], box['maximum'], world,
                                            projection, render['width'], render['height'])
        if rect is None:
            decisions[node] = dict(visible=False, screen_height_px=0.0,
                                   lod='shadow-only' if node in shadow_casters else 'culled')
        else:
            # Plane intersection tolerances can put a vertex just outside the raster.
            height = max(0.0, min(render['height'], rect[3]) - max(0.0, rect[1]))
            tier = 'LOD0' if height >= 256 - tolerance else 'LOD1' if height >= 64 - tolerance else 'LOD2'
            decisions[node] = dict(visible=True, screen_height_px=height, lod=tier)
    return decisions
