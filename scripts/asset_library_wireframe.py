"""Deterministic local wireframe contact sheets for exact AssetLibrary versions."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from model3d_mesh_import import import_canonical
from rig_errors import require

_MAX_DIMENSION = 2048
_MAX_PIXELS = 2_000_000
_MAX_MESHES = 64


def _edges(mesh, maximum):
    positions = np.asarray(mesh.positions, dtype=np.float64)
    triangles = np.asarray(mesh.triangles)
    require(positions.ndim == 2 and positions.shape[1] == 3 and np.isfinite(positions).all(),
            'WIRE_GEOMETRY', 'Mesh positions must be finite 3D points.')
    require(triangles.ndim == 2 and triangles.shape[1] == 3,
            'WIRE_GEOMETRY', 'Mesh triangles are malformed.')
    work = len(triangles) * 3
    require(work <= maximum,
            'WIRE_LIMIT', 'Triangle edge work exceeds its bound.')
    edges = set()
    for tri in triangles:
        a, b, c = (int(v) for v in tri)
        require(min(a, b, c) >= 0 and max(a, b, c) < len(positions),
                'WIRE_GEOMETRY', 'Triangle index is out of range.')
        edges.update((min(x, y), max(x, y)) for x, y in ((a, b), (b, c), (c, a)) if x != y)
        require(len(edges) <= maximum, 'WIRE_LIMIT', 'Unique wireframe edge work exceeds its bound.')
    return positions, sorted(edges), work


def _project(points, view):
    if view == 'front':
        return points[:, (0, 1)]
    if view == 'side':
        return points[:, (2, 1)]
    return np.column_stack(((points[:, 0] - points[:, 2]) / math.sqrt(2),
                            points[:, 1] + (points[:, 0] + points[:, 2]) / 4))


def render_contact_sheet(library, ref, entry, output, *, width=900, height=360,
                         max_edges=100_000, limits=None):
    """Render three bounded projections of one exact canonical mesh entry.

    The destination is replaced only after import, drawing and PNG encoding all
    succeed. The returned document binds the output pixels and projection setup.
    """
    require(isinstance(ref, dict) and set(ref) == {'id', 'version', 'sha256'},
            'WIRE_REFERENCE', 'An exact AssetRef is required.')
    require(isinstance(entry, str) and bool(entry), 'WIRE_ENTRY', 'Select an exact mesh entry.')
    require(type(width) is int and type(height) is int and 300 <= width <= _MAX_DIMENSION
            and 180 <= height <= _MAX_DIMENSION and width * height <= _MAX_PIXELS,
            'WIRE_LIMIT', 'Image dimensions exceed the bounded contact-sheet size.')
    require(type(max_edges) is int and 1 <= max_edges <= 1_000_000,
            'WIRE_LIMIT', 'Edge work limit must be a bounded positive integer.')
    with import_canonical(library, ref, entry=entry, limits=limits) as imported:
        meshes = imported.model.geometry.meshes
        require(1 <= len(meshes) <= _MAX_MESHES, 'WIRE_LIMIT', 'Mesh count exceeds the contact-sheet bound.')
        prepared = []
        remaining = max_edges
        for mesh in meshes:
            positions, edges, work = _edges(mesh, remaining)
            remaining -= work
            prepared.append((positions, edges, work))
        points = np.concatenate([item[0] for item in prepared], axis=0)
        projected = [_project(points, view) for view in ('front', 'side', 'oblique')]
        panel_w = width / 3 - 24
        panel_h = height - 86
        max_x = max(float(p[:, 0].max() - p[:, 0].min()) for p in projected)
        max_y = max(float(p[:, 1].max() - p[:, 1].min()) for p in projected)
        scale = .82 * min(panel_w / max(max_x, 1e-12), panel_h / max(max_y, 1e-12))

        image = Image.new('RGB', (width, height), '#fbfbfb')
        draw = ImageDraw.Draw(image)
        views = ('front', 'side', 'oblique')
        labels = ('Front · +Z', 'Side · +X', 'Oblique · +X/+Z')
        projection_records = []
        for i, (view, label) in enumerate(zip(views, labels)):
            left, right = i * width / 3, (i + 1) * width / 3
            draw.text((int(left + 12), 12), label, fill='#111111')
            draw.rectangle((int(left + 8), 38, int(right - 8), height - 36), outline='#dddddd')
            all_p = _project(points, view)
            center = (all_p.min(axis=0) + all_p.max(axis=0)) / 2
            cx, cy = (left + right) / 2, (height + 2) / 2
            for positions, edges, _ in prepared:
                p = _project(positions, view)
                xy = np.column_stack((cx + (p[:, 0] - center[0]) * scale,
                                      cy - (p[:, 1] - center[1]) * scale))
                for a, b in edges:
                    draw.line((tuple(xy[a]), tuple(xy[b])), fill='#263b50', width=1)
            rank = int(np.linalg.matrix_rank(all_p - all_p.mean(axis=0)))
            projection_records.append(dict(name=view, orientation=view, label=label,
                                           projection='orthographic', pixels_per_unit=scale,
                                           center=[float(x) for x in center],
                                           bounds=[float(x) for x in
                                                   (all_p[:, 0].min(), all_p[:, 1].min(),
                                                    all_p[:, 0].max(), all_p[:, 1].max())],
                                           flat=rank < 2))

        manifest = imported.provenance['manifest']
        fixture = bool(manifest.get('provenance', {}).get('fixture', False))
        draw.text((12, height - 25),
                  f"Asset {ref['id']} v{ref['version']} · fixture: {'yes' if fixture else 'no'} · wireframe omits materials, hidden surfaces and lighting",
                  fill='#333333')
        source_digest = next((record['sha256'] for record in imported.source_records
                              if record['path'] == entry), None)
        require(source_digest is not None, 'WIRE_SOURCE', 'Imported entry has no verified source digest.')
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.wireframe-', suffix='.png', dir=output.parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                image.save(stream, format='PNG', optimize=False, compress_level=9)
                stream.flush()
                os.fsync(stream.fileno())
            payload = Path(temporary).read_bytes()
            image_hash = hashlib.sha256(payload).hexdigest()
            os.replace(temporary, output)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        settings = dict(width=width, height=height, max_edges=max_edges, views=projection_records)
        return dict(schema_version=1, asset_ref=dict(ref), entry=entry, source_sha256=source_digest,
                    fixture=fixture, projections=projection_records,
                    edge_count=sum(len(edges) for _, edges, _ in prepared),
                    projection_settings=settings, image_sha256=image_hash,
                    image_width=width, image_height=height,
                    limitations=['Wireframe shows mesh edges only; it does not establish materials, hidden surfaces, lighting, readiness or approval.'])
