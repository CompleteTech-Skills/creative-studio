"""Two repeatable engineering texture sets, encoded as PNG and Texture3D documents.

``generate_texture_set`` returns ``maps`` (name to PNG bytes), ``documents``
(name to Texture3D document), and ``recipe``. The duplicate last row and column
represent the same periodic sample as the first. Derivatives are taken on the
unique samples before those edges are appended. Rows run downwards; normal green
is positive along increasing texture V (upwards), following OpenGL convention.
The epoch in provenance is a deterministic fixture marker, not a creation time.
Callers must supply their own attribution, license and actual creation time for
published assets. PNG byte reproducibility is within the same Pillow/zlib build.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image

# Six output maps are admitted together, before constructing any pixel arrays.
MAX_TOTAL_PIXELS = 6 * 2048 * 2048
KINDS = ('brushed_metal', 'woven_fabric')


def _png(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format='PNG', compress_level=9)
    return stream.getvalue()


def _edge(array):
    """Append periodic boundary samples without differentiating duplicated edges."""
    return np.concatenate((np.concatenate((array, array[:, :1]), axis=1),
                           np.concatenate((array[:1], array[:1, :1]), axis=1)), axis=0)


def _quantize(array):
    return np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)


def generate_texture_set(kind, *, width=512, height=512, seed=0):
    """Generate periodic maps at 8-bit precision; dimensions include duplicated edges.

    Dimensions are 16..4096; the six maps together may contain at most
    MAX_TOTAL_PIXELS pixels. Seed is an unsigned 64-bit integer.
    """
    if kind not in KINDS or not isinstance(kind, str):
        raise ValueError('unsupported texture recipe')
    if (type(width) is not int or type(height) is not int or
            not 16 <= width <= 4096 or not 16 <= height <= 4096 or
            6 * width * height > MAX_TOTAL_PIXELS):
        raise ValueError('texture dimensions exceed the pixel budget')
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('seed must be an unsigned 64-bit integer')

    rng = np.random.default_rng(seed)
    x = np.arange(width - 1, dtype=np.float64)[None, :] * (2 * np.pi / (width - 1))
    y = np.arange(height - 1, dtype=np.float64)[:, None] * (2 * np.pi / (height - 1))
    phases = rng.uniform(0, 2 * np.pi, 12)
    if kind == 'brushed_metal':
        # Mostly horizontal scratches, with weak variations along their length.
        field = (0.5 + 0.13 * np.sin(7*y + phases[0] + 0.22*np.sin(2*x + phases[1]))
                 + 0.08*np.sin(13*y + phases[2]) + 0.035*np.sin(3*x + 5*y + phases[3]))
        rough = 0.26 + 0.35 * field
        rgb = np.stack((0.43 + 0.31*field, 0.46 + 0.30*field, 0.50 + 0.28*field), axis=-1)
        metal = 1.0
    else:
        # Alternating warp/weft crowns and crossing relief, with seeded variation.
        warp = np.cos(8*x + phases[0])
        weft = np.cos(8*y + phases[1])
        field = (0.5 + 0.12*warp + 0.12*weft
                 + 0.10*warp*weft + 0.035*np.sin(3*x + 2*y + phases[2]))
        rough = 0.66 + 0.25*field
        rgb = np.stack((0.20 + 0.44*field, 0.11 + 0.31*field, 0.07 + 0.23*field), axis=-1)
        metal = 0.0

    # Central periodic derivatives in the unique domain. Top-down image rows
    # reverse the V axis, hence the positive row derivative in the green channel.
    # Scale for each axis's sample spacing, preserving the gain at 65 samples.
    dx = (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) * (0.5 * (width - 1) / 64)
    dy = (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) * (0.5 * (height - 1) / 64)
    normal = np.stack((-2*dx, 2*dy, np.ones_like(field)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    # Match the previous gain at 65 samples per axis, while measuring each
    # second derivative in the same periodic coordinate system.
    reference_step = 2 * np.pi / 64
    step_x = 2 * np.pi / (width - 1)
    step_y = 2 * np.pi / (height - 1)
    curvature_x = (np.roll(field, 1, 1) + np.roll(field, -1, 1) - 2*field) / step_x**2
    curvature_y = (np.roll(field, 1, 0) + np.roll(field, -1, 0) - 2*field) / step_y**2
    laplacian = (curvature_x + curvature_y) * reference_step**2
    ao = 1 - np.clip(2 * laplacian, 0, 0.55)
    rgba = np.concatenate((_quantize(rgb), np.full((*field.shape, 1), 255, dtype=np.uint8)), axis=-1)
    arrays = {'base_color': rgba, 'height': _quantize(field),
              'normal': _quantize(normal * 0.5 + 0.5),
              'metallic': np.full(field.shape, round(255*metal), dtype=np.uint8),
              'roughness': _quantize(rough), 'ao': _quantize(ao)}
    maps = {name: _png(_edge(array)) for name, array in arrays.items()}
    documents = {}
    for name, payload in maps.items():
        resource_id = f'{kind}-{name}-{seed}-{width}x{height}'
        role = {'base_color': 'base-color', 'ao': 'occlusion'}.get(name, name)
        documents[name] = {
            'schema_version': 1, 'id': resource_id, 'version': '1.0.0',
            'kind': 'texture3d', 'dependencies': [], 'capabilities': [],
            'provenance': {'origin': 'procedural-fixture', 'tool': 'lookdev_procedural_textures',
                           'created_at': '1970-01-01T00:00:00Z', 'source_hashes': [],
                           'attribution': 'Procedural fixture',
                           'license': {'identifier': 'unspecified', 'source': 'Owner determination required'}},
            'validation_status': 'unvalidated',
            'file': {'path': f'{resource_id}.png', 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)},
            'role': role, 'encoding': 'srgb' if name == 'base_color' else 'data',
            'width': width, 'height': height,
            'channels': 4 if name == 'base_color' else 3 if name == 'normal' else 1,
            'bit_depth': 8, 'wrap': 'repeat', 'filter': 'linear',
            'normal_orientation': 'opengl-positive-y' if name == 'normal' else 'not-applicable',
        }
    return {'maps': maps, 'documents': documents,
            'recipe': {'kind': kind, 'seed': seed, 'width': width, 'height': height}}
