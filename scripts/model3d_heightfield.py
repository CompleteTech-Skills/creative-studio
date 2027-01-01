"""Bounded, single-image relief meshes with explicit physical dimensions.

Rows sample from +Z to -Z and columns from -X to +X. The front is the
observed grayscale surface; the flat rear and sealed perimeter are inferred.
"""
from __future__ import annotations

import hashlib
import io
import math
import numbers
from dataclasses import dataclass

import numpy as np
from PIL import Image

from model3d_primitives import editable_mesh
from rig_contracts import DEFAULT_LIMITS
from rig_errors import RigError, require


@dataclass(frozen=True)
class Heightfield:
    """Editable mesh plus exact source digest and explicit surface attribution."""
    mesh: object
    source_digest: str
    sampling_orientation: str
    inferred_surfaces: tuple[str, ...]
    _editable: object

    @property
    def source_sha256(self):
        """Compatibility spelling for the SHA-256 source digest."""
        return self.source_digest

    def geometry(self):
        """Return the native Model3D geometry in canonical meters."""
        return self._editable.geometry()


def _positive(value, name):
    require(isinstance(value, numbers.Real) and not isinstance(value, (bool, np.bool_))
            and math.isfinite(value) and value > 0,
            'MODEL3D_PARAMETER', f'{name} must be a finite positive number.')
    return float(value)


def heightfield(image_bytes, *, width, height, relief, backing_thickness,
                max_dimension=512, limits=None):
    """Build a watertight heightfield from encoded grayscale ``image_bytes``.

    All dimensions are meters. Gray 0..255 maps to front Y 0..relief; the
    backing occupies Y=-backing_thickness. Only unambiguous L and LA image
    modes are accepted. Alpha in LA is ignored; luminance is the sampled field.
    """
    width = _positive(width, 'width')
    height = _positive(height, 'height')
    relief = _positive(relief, 'relief')
    backing_thickness = _positive(backing_thickness, 'backing_thickness')
    require(isinstance(image_bytes, (bytes, bytearray, memoryview)), 'MODEL3D_IMAGE',
            'image_bytes must contain encoded image bytes.')
    budget = dict(DEFAULT_LIMITS)
    if limits is not None:
        require(isinstance(limits, dict) and not set(limits) - set(budget),
                'MODEL3D_PARAMETER', 'Unknown geometry limit.')
        for key, value in limits.items():
            require(isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_)) and value > 0,
                    'MODEL3D_PARAMETER', f'{key} limit must be a positive integer.')
            budget[key] = int(value)
    require(len(image_bytes) <= budget['source_bytes'], 'RIG_LIMIT_SOURCE_BYTES',
            'Image source byte budget exceeded.')
    data = bytes(image_bytes)
    require(isinstance(max_dimension, numbers.Integral) and not isinstance(max_dimension, bool)
            and 2 <= max_dimension <= 4096, 'MODEL3D_PARAMETER', 'max_dimension must be an integer from 2 to 4096.')
    try:
        image = Image.open(io.BytesIO(data))
    except Exception as exc:
        raise RigError('MODEL3D_IMAGE', 'Could not decode image bytes.') from exc
    with image:
        w, h = image.size
        require(2 <= w <= max_dimension and 2 <= h <= max_dimension,
                'MODEL3D_IMAGE_DIMENSIONS', 'Image dimensions exceed the bounded sampling range.')
        require(image.mode in ('L', 'LA'), 'MODEL3D_IMAGE_MODE',
                'Only grayscale L or grayscale-alpha LA images are accepted.')
        pixels = w * h
        perimeter = 2 * (w + h) - 4
        vertex_count = 2 * pixels
        triangle_count = 4 * (w - 1) * (h - 1) + 2 * perimeter
        require(vertex_count <= budget['vertices'], 'RIG_LIMIT_VERTICES', 'Heightfield vertex budget exceeded.')
        require(triangle_count <= budget['triangles'], 'RIG_LIMIT_TRIANGLES', 'Heightfield triangle budget exceeded.')
        # Account for the native mesh work arrays plus the temporary Python
        # point/face lists built below, before either is allocated.
        estimate = ((vertex_count * 24 + triangle_count * 3 * 16
                     + vertex_count * 48 + triangle_count * 32) * 8
                    + vertex_count * 100 + triangle_count * 200 + pixels * 16)
        require(estimate <= budget['memory_bytes'], 'RIG_LIMIT_MEMORY', 'Heightfield working memory budget exceeded.')
        sampled = np.asarray(image.convert('L'), dtype=np.uint8)
    points = []
    for row in range(h):
        z = height / 2 - height * row / (h - 1)
        for col in range(w):
            x = -width / 2 + width * col / (w - 1)
            y = relief * (int(sampled[row, col]) / 255.0)
            points.append([x, y, z])
    back_offset = len(points)
    for row in range(h):
        z = height / 2 - height * row / (h - 1)
        for col in range(w):
            x = -width / 2 + width * col / (w - 1)
            points.append([x, -backing_thickness, z])
    faces = []
    for row in range(h - 1):
        for col in range(w - 1):
            a = row*w + col; b = a+1; d = (row+1)*w+col; c = d+1
            faces.extend([[a,b,c], [a,c,d]])
            faces.extend([[back_offset+a, back_offset+c, back_offset+b],
                          [back_offset+a, back_offset+d, back_offset+c]])
    boundary = list(range(w)) + [r*w+w-1 for r in range(1,h)] + \
               list(range((h-1)*w+w-2, (h-1)*w-1, -1)) + [r*w for r in range(h-2,0,-1)]
    for i, a in enumerate(boundary):
        b = boundary[(i+1) % len(boundary)]
        faces.extend([[a, back_offset+a, back_offset+b], [a, back_offset+b, b]])
    result = editable_mesh(points, faces, name='image-heightfield', mesh_id='image-heightfield')
    return Heightfield(result.mesh, hashlib.sha256(data).hexdigest(),
                       'columns left(-X) to right(+X); rows top(+Z) to bottom(-Z); front(+Y)',
                       ('sealed perimeter side walls', 'flat rear surface'), result)
