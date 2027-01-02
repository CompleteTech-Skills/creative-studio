"""End-to-end 3D acceptance for layered SVG -> decomposition -> trace -> extrude -> GLB.

Complements tests/test_vector_svg_acceptance.py (2D mask-only acceptance) by
exercising the full 3D badge roundtrip without requiring Blender or Inkscape.
Native checks and independent pygltflib decoding always run offline; Khronos
glTF Validator runs in its own test when the pinned local Node package exists.
"""
import collections
import hashlib
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
from pygltflib import GLTF2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

from character_decomposition import load_decomposition, validate_decomposition
from model3d_interchange import export_mesh
from rig_import import load_character_model
from rig_interop import validate_gltf
import vector_svg
import vector_svg_decomp
import vector_svg_extrude
import vector_svg_trace

CANVAS = (40, 32)
METERS_PER_UNIT = 0.01
THICKNESS_M = 0.02

# Asymmetric notched badge with an off-center through-hole (integer SVG px).
# Top half extends x=20..30; bottom half extends x=20..36 so neither X nor Y
# is symmetric. Hole is shifted left and down relative to the outer bbox.
BADGE_OUTER = [(20, 4), (30, 4), (30, 10), (36, 10), (36, 26), (20, 26)]
BADGE_HOLE = [(23, 16), (23, 22), (28, 22), (28, 16)]
FIXTURE_SOLID_AREA_PX2 = 16 * 22 - 6 * 6 - 5 * 6  # 286 px^2

BADGE_HOLE_CENTER_SVG = (25.5, 19.0)
BADGE_NOTCH_POINT_SVG = (33.0, 7.0)     # empty upper-right notch
BADGE_LOWER_RIGHT_SVG = (33.0, 22.0)    # solid lower-right corner
BADGE_LEFT_WALL_SVG = (21.5, 19.0)      # solid left of hole
BADGE_RIGHT_WALL_SVG = (31.0, 19.0)     # solid right of hole
BADGE_TOP_WALL_SVG = (25.5, 12.0)       # solid above hole
BADGE_BOTTOM_WALL_SVG = (25.5, 24.0)    # solid below hole

FIXTURE_SVG = (
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{CANVAS[0]}" height="{CANVAS[1]}" '
    f'viewBox="0 0 {CANVAS[0]} {CANVAS[1]}">'
    '<g id="torso"><path fill="#446688" d="M 4 14 L 16 14 L 16 28 L 4 28 Z"/></g>'
    '<g id="head"><path fill="#ddbb99" d="M 6 4 L 14 4 L 14 16 L 6 16 Z"/></g>'
    '<g id="badge"><path fill="#cc4422" fill-rule="evenodd" d="'
    + ' '.join('M ' + ' L '.join(f'{x} {y}' for x, y in ring) + ' Z'
               for ring in (BADGE_OUTER, BADGE_HOLE))
    + '"/></g>'
    '</svg>'
).encode('utf-8')


def _validator_package_json():
    import os
    root = Path(os.environ.get('HATCH_GLTF_VALIDATOR_ROOT',
                               ROOT / 'tools/rig/node_modules/gltf-validator'))
    return root / 'package.json'


def _polygon_area_2d(ring):
    return abs(sum(a[0] * b[1] - a[1] * b[0]
                   for a, b in zip(ring, ring[1:] + ring[:1]))) / 2.0


def _shape_area_2d(shape):
    # Even-odd fill area: largest ring is outer; nested rings subtract.
    areas = []
    for subpath in shape.subpaths:
        pts = [subpath.start] + [seg[0] for seg in subpath.segments]
        if len(pts) > 1 and pts[-1] == pts[0]:
            pts.pop()
        areas.append(_polygon_area_2d(pts))
    areas.sort(reverse=True)
    return sum(area if i % 2 == 0 else -area for i, area in enumerate(areas))


def _decode_accessor(gltf, blob, accessor_index):
    accessor = gltf.accessors[accessor_index]
    view = gltf.bufferViews[accessor.bufferView]
    component_formats = {
        5120: ('b', 1), 5121: ('B', 1),
        5122: ('h', 2), 5123: ('H', 2),
        5125: ('I', 4), 5126: ('f', 4),
    }
    type_counts = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
    fmt_char, comp_size = component_formats[accessor.componentType]
    count = type_counts[accessor.type]
    elem_size = comp_size * count
    stride = view.byteStride or elem_size
    base = (view.byteOffset or 0) + (accessor.byteOffset or 0)
    pattern = '<' + fmt_char * count
    values = [struct.unpack_from(pattern, blob, base + i * stride)
              for i in range(accessor.count)]
    return values


def _decode_glb_with_pygltflib(glb_path):
    """Independently reopen a GLB using pygltflib without rig_import."""
    gltf = GLTF2().load(str(glb_path))
    blob = gltf.binary_blob()
    primitive = gltf.meshes[0].primitives[0]
    raw_positions = _decode_accessor(gltf, blob, primitive.attributes.POSITION)
    raw_indices = _decode_accessor(gltf, blob, primitive.indices)
    positions = np.asarray(raw_positions, dtype=np.float64)
    flat_indices = np.asarray([item[0] for item in raw_indices], dtype=np.int64)
    triangles = flat_indices.reshape((-1, 3))
    return positions, triangles, gltf


def _mesh_topology_metrics(positions, triangles):
    directed = collections.Counter()
    undirected = collections.Counter()
    degenerate = 0
    volume6 = 0.0
    for face in triangles:
        a, b, c = (int(face[0]), int(face[1]), int(face[2]))
        pa, pb, pc = positions[a], positions[b], positions[c]
        cross = np.cross(pb - pa, pc - pa)
        if np.linalg.norm(cross) == 0.0:
            degenerate += 1
        volume6 += float(np.dot(pa, np.cross(pb, pc)))
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] += 1
            undirected[(min(u, v), max(u, v))] += 1
    duplicate_directed = sum(1 for c in directed.values() if c != 1)
    missing_opposite = sum(1 for (u, v) in directed if directed[(v, u)] != 1)
    boundary_edges = sum(1 for c in undirected.values() if c == 1)
    nonmanifold_edges = sum(1 for c in undirected.values() if c != 2)
    used_vertices = len({int(i) for face in triangles for i in face})
    unique_edges = len(undirected)
    return {
        'vertices': used_vertices,
        'edges': unique_edges,
        'faces': len(triangles),
        'euler': used_vertices - unique_edges + len(triangles),
        'duplicate_directed': duplicate_directed,
        'missing_opposite': missing_opposite,
        'boundary_edges': boundary_edges,
        'nonmanifold_edges': nonmanifold_edges,
        'degenerate_faces': degenerate,
        'volume': volume6 / 6.0,
    }


def _point_in_cap_xy(positions, triangles, z_target, x, y, eps=1e-6):
    """Return True if any triangle on plane z == z_target contains (x, y)."""
    for face in triangles:
        pts = positions[face]
        if not np.all(np.abs(pts[:, 2] - z_target) <= eps):
            continue
        ax, ay = pts[0, 0], pts[0, 1]
        bx, by = pts[1, 0], pts[1, 1]
        cx, cy = pts[2, 0], pts[2, 1]
        d1 = (x - bx) * (ay - by) - (ax - bx) * (y - by)
        d2 = (x - cx) * (by - cy) - (bx - cx) * (y - cy)
        d3 = (x - ax) * (cy - ay) - (cx - ax) * (y - ay)
        has_neg = (d1 < -1e-12) or (d2 < -1e-12) or (d3 < -1e-12)
        has_pos = (d1 > 1e-12) or (d2 > 1e-12) or (d3 > 1e-12)
        if not (has_neg and has_pos):
            return True
    return False


def _extrude_and_export(shape, out_dir, *, matrix=vector_svg.IDENTITY,
                        meters_per_unit=METERS_PER_UNIT, thickness_m=THICKNESS_M):
    """Run extrusion before touching the export destination."""
    geometry = vector_svg_extrude.extrude_shape(shape, matrix, meters_per_unit, thickness_m)
    export_mesh(geometry, out_dir, format='glb')
    return geometry


def _build_badge_glb(folder):
    source = Path(folder) / 'fixture.svg'
    source.write_bytes(FIXTURE_SVG)
    decomp_dir = Path(folder) / 'decomp'
    vector_svg_decomp.convert_svg(source, decomp_dir)
    manifest = load_decomposition(decomp_dir)
    ordered = sorted(manifest['components'], key=lambda c: c['z_index'])
    masks = []
    for comp in ordered:
        with Image.open(decomp_dir / comp['mask']['path']) as img:
            masks.append((comp['id'], img.copy()))
    traced_bytes = vector_svg_trace.trace_svg(masks, epsilon_px=0.0)
    traced_doc = vector_svg.parse_svg(traced_bytes)
    badge_layer = next(layer for layer in traced_doc.layers
                       if vector_svg_trace.layer_name(layer.id) == 'badge')
    out_dir = Path(folder) / 'badge-glb'
    geometry = _extrude_and_export(badge_layer.node, out_dir)
    return decomp_dir, manifest, traced_doc, badge_layer.node, geometry, out_dir


class VectorSvg3dAcceptanceTests(unittest.TestCase):
    def test_layered_fixture_decompose_trace_extrude_glb_roundtrip(self):
        # 1. Parse original layered SVG fixture.
        fixture_doc = vector_svg.parse_svg(FIXTURE_SVG)
        self.assertEqual([layer.id for layer in fixture_doc.layers], ['torso', 'head', 'badge'])
        self.assertFalse(fixture_doc.unsupported)

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'fixture.svg'
            source.write_bytes(FIXTURE_SVG)

            # 2. Produce real decomposition layers and validate.
            decomp_dir = Path(folder) / 'decomp'
            vector_svg_decomp.convert_svg(source, decomp_dir)
            manifest = load_decomposition(decomp_dir)
            self.assertTrue(validate_decomposition(decomp_dir, manifest, write=False)['ok'])
            self.assertEqual(manifest['extensions']['vector_svg']['sha256'],
                             hashlib.sha256(FIXTURE_SVG).hexdigest())
            ordered = sorted(manifest['components'], key=lambda c: c['z_index'])
            self.assertEqual([c['id'] for c in ordered], ['torso', 'head', 'badge'])

            # 3. Trace decomposition masks to layered SVG and re-parse.
            masks = []
            for comp in ordered:
                with Image.open(decomp_dir / comp['mask']['path']) as img:
                    masks.append((comp['id'], img.copy()))
            traced_bytes = vector_svg_trace.trace_svg(masks, epsilon_px=0.0)
            traced_doc = vector_svg.parse_svg(traced_bytes)
            self.assertFalse(traced_doc.unsupported)
            self.assertEqual([vector_svg_trace.layer_name(layer.id) for layer in traced_doc.layers],
                             ['torso', 'head', 'badge'])

            # 4. Extrude all three traced layers; verify genus-0 torso/head and genus-1 badge.
            for layer in traced_doc.layers:
                name = vector_svg_trace.layer_name(layer.id)
                geom = vector_svg_extrude.extrude_shape(
                    layer.node, vector_svg.IDENTITY, METERS_PER_UNIT, THICKNESS_M)
                metrics = _mesh_topology_metrics(geom.meshes[0].positions, geom.meshes[0].triangles)
                with self.subTest(layer=name):
                    self.assertEqual(metrics['duplicate_directed'], 0)
                    self.assertEqual(metrics['missing_opposite'], 0)
                    self.assertEqual(metrics['boundary_edges'], 0)
                    self.assertEqual(metrics['nonmanifold_edges'], 0)
                    self.assertEqual(metrics['degenerate_faces'], 0)
                    self.assertGreater(metrics['volume'], 0.0)
                    expected_euler = 0 if name == 'badge' else 2
                    self.assertEqual(metrics['euler'], expected_euler)

            # 5. Export badge with model3d_interchange.export_mesh (GLB).
            badge_node = next(layer.node for layer in traced_doc.layers
                              if vector_svg_trace.layer_name(layer.id) == 'badge')
            export_a = Path(folder) / 'badge-a'
            export_b = Path(folder) / 'badge-b'
            badge_geometry = _extrude_and_export(badge_node, export_a)
            _extrude_and_export(badge_node, export_b)
            glb_path = export_a / 'model.glb'
            self.assertTrue((export_a / 'manifest.json').is_file())
            self.assertTrue(glb_path.is_file())
            # Deterministic output bytes across repeated exports.
            self.assertEqual(hashlib.sha256(glb_path.read_bytes()).hexdigest(),
                             hashlib.sha256((export_b / 'model.glb').read_bytes()).hexdigest())

            # 6. Independently reopen GLB via pygltflib (not rig_import).
            positions, triangles, _gltf = _decode_glb_with_pygltflib(glb_path)
            # Cross-check against native rig_import reader.
            native = load_character_model(glb_path).geometry
            self.assertEqual(len(positions), native.vertex_count)
            self.assertEqual(len(triangles), native.triangle_count)
            self.assertEqual(len(triangles), badge_geometry.triangle_count)

            # 7. Dimensions in meters, Y-up orientation, and thickness.
            mins = positions.min(axis=0)
            maxs = positions.max(axis=0)
            spans = maxs - mins
            s = METERS_PER_UNIT
            # Marching-squares tracing hits exact outer pixel edges (20..36, 4..26).
            self.assertAlmostEqual(mins[0], 20 * s, places=6)
            self.assertAlmostEqual(maxs[0], 36 * s, places=6)
            self.assertAlmostEqual(spans[0], 16 * s, places=6)
            # Y-up flip: SVG top y=4 -> max Y=-0.04; SVG bottom y=26 -> min Y=-0.26.
            self.assertAlmostEqual(mins[1], -26 * s, places=6)
            self.assertAlmostEqual(maxs[1], -4 * s, places=6)
            self.assertAlmostEqual(spans[1], 22 * s, places=6)
            # Thickness along Z: back at Z=0, front at Z=THICKNESS_M.
            self.assertAlmostEqual(mins[2], 0.0, places=6)
            self.assertAlmostEqual(maxs[2], THICKNESS_M, places=6)
            self.assertAlmostEqual(spans[2], THICKNESS_M, places=6)

            # 8. Asymmetric notch and through-hole position on both front and back caps.
            for z_plane in (0.0, THICKNESS_M):
                with self.subTest(z_plane=z_plane):
                    hx, hy = BADGE_HOLE_CENTER_SVG[0] * s, -BADGE_HOLE_CENTER_SVG[1] * s
                    nx, ny = BADGE_NOTCH_POINT_SVG[0] * s, -BADGE_NOTCH_POINT_SVG[1] * s
                    self.assertFalse(_point_in_cap_xy(positions, triangles, z_plane, hx, hy),
                                     'through-hole center must remain open')
                    self.assertFalse(_point_in_cap_xy(positions, triangles, z_plane, nx, ny),
                                     'upper-right notch must remain open (checks Y-up flip)')
                    for sx, sy in (BADGE_LOWER_RIGHT_SVG, BADGE_LEFT_WALL_SVG,
                                   BADGE_RIGHT_WALL_SVG, BADGE_TOP_WALL_SVG,
                                   BADGE_BOTTOM_WALL_SVG):
                        self.assertTrue(
                            _point_in_cap_xy(positions, triangles, z_plane, sx * s, -sy * s),
                            f'solid fixture point {(sx, sy)} must be covered on cap z={z_plane}')

            # Verify interior opening (hole) bounds directly from side-wall vertices.
            interior_pts = np.array([
                p for p in positions
                if (22.5 * s <= p[0] <= 28.5 * s) and (-22.5 * s <= p[1] <= -15.5 * s)
            ])
            self.assertGreaterEqual(len(interior_pts), 8)
            hole_center_3d = (interior_pts[:, :2].min(axis=0) + interior_pts[:, :2].max(axis=0)) / 2
            np.testing.assert_allclose(
                hole_center_3d,
                [BADGE_HOLE_CENTER_SVG[0] * s, -BADGE_HOLE_CENTER_SVG[1] * s],
                atol=1e-6)
            hole_span_3d = interior_pts[:, :2].max(axis=0) - interior_pts[:, :2].min(axis=0)
            np.testing.assert_allclose(hole_span_3d, [5 * s, 6 * s], atol=1e-6)

            # 9. Volume and manifold edge counts on independently decoded indexed geometry.
            metrics = _mesh_topology_metrics(positions, triangles)
            self.assertEqual(metrics['duplicate_directed'], 0)
            self.assertEqual(metrics['missing_opposite'], 0)
            self.assertEqual(metrics['boundary_edges'], 0)
            self.assertEqual(metrics['nonmanifold_edges'], 0)
            self.assertEqual(metrics['degenerate_faces'], 0)
            self.assertEqual(metrics['euler'], 0)  # closed genus-1 badge (1 through-hole)

            expected_traced_volume = _shape_area_2d(badge_node) * (s ** 2) * THICKNESS_M
            self.assertAlmostEqual(metrics['volume'], expected_traced_volume, places=9)
            # On this badge, marching-squares corner chamfers cancel exactly:
            # 5 convex outer (-5/8) + 1 concave outer (+1/8) + 4 hole (+4/8) = 0 px^2.
            nominal_volume = FIXTURE_SOLID_AREA_PX2 * (s ** 2) * THICKNESS_M
            self.assertAlmostEqual(metrics['volume'], nominal_volume, places=8)

    def test_malformed_contour_fails_before_output(self):
        cases = [
            ('self-intersecting', 'M 0 0 L 10 10 L 0 10 L 10 0 Z', 'intersect'),
            ('open-subpath', 'M 0 0 L 10 0 L 10 10', '(?i)open'),
            ('hole-touches-outer',
             'M 0 0 L 10 0 L 10 10 L 0 10 Z M 0 2 L 3 2 L 3 5 L 0 5 Z', 'touch'),
        ]
        with tempfile.TemporaryDirectory() as folder:
            for name, path_data, pattern in cases:
                svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">'
                       f'<path fill="#000" fill-rule="evenodd" d="{path_data}"/></svg>').encode()
                node = vector_svg.parse_svg(svg).layers[0].node
                out_dir = Path(folder) / name
                with self.subTest(case=name):
                    with self.assertRaisesRegex(ValueError, pattern):
                        _extrude_and_export(node, out_dir)
                    self.assertFalse(out_dir.exists(), 'failed extrusion must not create output dir')
                    self.assertFalse((out_dir / 'model.glb').exists())

    @unittest.skipUnless(
        shutil.which('node') is not None and _validator_package_json().is_file(),
        'Requires Node and the local pinned Khronos gltf-validator package')
    def test_khronos_validation_when_available(self):
        with tempfile.TemporaryDirectory() as folder:
            _, _, _, _, _, out_dir = _build_badge_glb(folder)
            report = validate_gltf(out_dir / 'model.glb')
            self.assertTrue(report['ok'], report)
            self.assertEqual(report['issues']['numErrors'], 0)
            self.assertFalse(report['issues']['truncated'])


if __name__ == '__main__':
    unittest.main()
