"""Convex collision proxies: closure, convexity and enclosure checked without the code under test."""
from collections import Counter
import contextlib
import copy
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import numpy as np
import model3d_colliders as colliders
from model3d_collider_contracts import validate_colliders
from model3d_colliders import export_colliders, generate_colliders, physics_body
from model3d_interchange import export_mesh
from model3d_primitives import primitive
from model3d_topology import subdivide_mesh
from physics_contracts import validate_contract
from rig_errors import RigError
from rig_import import load_character_model
from rig_models import Geometry, Mesh

ROOT = Path(__file__).resolve().parents[1]
MATERIAL = dict(name='diffuse', pbrMetallicRoughness=dict(metallicFactor=0., roughnessFactor=.65))
CUBE = np.array([[x, y, z] for x in (0., 1.) for y in (0., 1.) for z in (0., 1.)])
CUBE_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                       [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def geometry(*meshes):
    return Geometry(list(meshes), [MATERIAL, MATERIAL])


def box(mesh_id, size=(1, 1, 1), at=(0, 0, 0), **options):
    return Mesh(mesh_id, CUBE * size + at, CUBE_FACES.copy(), **options)


def cloud(points, name='cloud'):
    """A mesh that uses every point; its triangles do not matter for a hull."""
    index = np.arange(len(points))
    return Mesh(name, np.asarray(points, float), np.stack([index, np.roll(index, -1), np.roll(index, -2)], axis=1))


def join(name, *meshes):
    offsets = np.cumsum([0] + [len(mesh.positions) for mesh in meshes])
    return Mesh(name, np.concatenate([mesh.positions for mesh in meshes]),
                np.concatenate([mesh.triangles + offset for mesh, offset in zip(meshes, offsets)]))


def facets(mesh):
    """The same surface with separate corners for every triangle, as an STL file stores it."""
    points = mesh.positions[mesh.triangles].reshape(-1, 3)
    return Mesh(mesh.id, points, np.arange(len(points)).reshape(-1, 3))


def planes(mesh):
    """Exact outward normal and height of every face, and the corner points as fractions."""
    corners, result = [[Fraction(x) for x in point] for point in mesh.positions.tolist()], []
    for face in mesh.triangles.tolist():
        a, b, c = (corners[i] for i in face)
        u, v = ([q[i] - a[i] for i in range(3)] for q in (b, c))
        normal = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
        result.append((normal, sum(n * x for n, x in zip(normal, a))))
    return result, corners


def encloses(mesh, points):
    return all(sum(n * x for n, x in zip(normal, point)) <= height for normal, height in planes(mesh)[0]
               for point in points)


def rotation(seed):
    return np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))[0]


class ColliderCase(unittest.TestCase):
    def refuses(self, code, operation):
        with self.assertRaises(RigError) as caught:
            operation()
        self.assertEqual(caught.exception.report['code'], code)
        return caught.exception.report

    def assert_proxy(self, mesh, record, points):
        """Check closure by edge counts, convexity in exact fractions, and distance outside."""
        faces = mesh.triangles.tolist()
        uses = Counter((a, b) for face in faces for a, b in zip(face, face[1:] + face[:1]))
        self.assertTrue(all(count == 1 and uses[(b, a)] == 1 for (a, b), count in uses.items()))
        self.assertEqual({index for face in faces for index in face}, set(range(len(mesh.positions))))
        self.assertEqual(len(mesh.positions) - len(uses) // 2 + len(faces), 2)
        exact, corners = planes(mesh)
        self.assertTrue(all(any(normal) for normal, _ in exact))
        self.assertTrue(encloses(mesh, corners))
        a, b, c = (mesh.positions[mesh.triangles[:, i]] for i in range(3))
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        outside = (np.asarray(points, float) @ normal.T - (a * normal).sum(axis=1)).max()
        self.assertLessEqual(outside, record['max_outside_m'] + 1e-12 * np.abs(points).max())
        # GLB files store float32, so a proxy must survive that unchanged.
        np.testing.assert_array_equal(mesh.positions.astype(np.float32), mesh.positions)
        self.assertGreater(record['volume'], 0)
        self.assertGreater(np.linalg.eigvalsh(record['inertia_approx'])[0], 0)
        self.assertEqual((record['vertices'], record['triangles'], record['boundary_edges']),
                         (len(mesh.positions), len(faces), 0))

    def one(self, mesh, **options):
        result = generate_colliders(geometry(mesh), **options)
        self.assertEqual(result.record['hull_count'], 1)
        proxy, record = result.geometry.meshes[0], result.record['colliders'][0]
        self.assert_proxy(proxy, record, mesh.positions[np.unique(mesh.triangles)])
        return proxy, record


class HullTests(ColliderCase):
    def test_divided_box_keeps_only_its_corners(self):
        mesh = subdivide_mesh(box('crate', (2, 1, .5), (3, 0, 0)), levels=4)
        before = copy.deepcopy(mesh)
        proxy, record = self.one(mesh)
        np.testing.assert_array_equal(mesh.positions, before.positions)
        self.assertEqual((len(proxy.positions), len(proxy.triangles), proxy.id), (8, 12, 'crate_col'))
        self.assertEqual({tuple(p) for p in proxy.positions.tolist()},
                         {(x, y, z) for x in (3., 5.) for y in (0., 1.) for z in (0., .5)})
        self.assertAlmostEqual(record['volume'], 1, places=12)
        self.assertAlmostEqual(record['source_volume'], 1, places=12)
        self.assertFalse(record['thickened'])
        np.testing.assert_allclose(record['center_of_mass'], [4, .5, .25], atol=1e-12)
        expected = np.diag([1 + .25, 4 + .25, 4 + 1]) * 1000 / 12
        np.testing.assert_allclose(record['inertia_approx'], expected, atol=1e-9)

    def test_sphere_mass_properties_match_the_solid_ball(self):
        mesh = primitive('sphere', {'segments': 32, 'rings': 16}).geometry().meshes[0]
        _, record = self.one(mesh, density_kg_m3=500)
        # The polyhedron lies just inside a ball of radius .5.
        ball = 4 / 3 * math.pi * .125
        self.assertTrue(.96 * ball < record['volume'] < ball)
        self.assertAlmostEqual(record['volume'], record['source_volume'], places=6)
        np.testing.assert_allclose(record['center_of_mass'], [0, 0, 0], atol=1e-6)
        np.testing.assert_allclose(record['inertia_approx'], np.eye(3) * .4 * 500 * ball * .25, rtol=.06, atol=1e-3)

    def test_hollow_parts_are_filled_and_the_record_shows_it(self):
        ring = primitive('torus', {}).geometry().meshes[0]
        _, record = self.one(ring)
        self.assertGreater(record['volume'], 1.2 * record['source_volume'])
        open_ring = Mesh('open', ring.positions, ring.triangles[1:])
        self.assertIsNone(self.one(open_ring)[1]['source_volume'])
        inside_out = Mesh('turned', ring.positions, ring.triangles[:, ::-1])
        self.assertIsNone(self.one(inside_out)[1]['source_volume'])

    def test_random_and_degenerate_point_sets_stay_closed_and_convex(self):
        random = np.random.default_rng(5)
        turn = np.arange(24) * math.pi / 12
        circle = np.stack([np.cos(turn), np.sin(turn), 0 * turn], axis=1)
        sets = dict(
            normal=random.normal(size=(60, 3)), lattice=random.integers(0, 4, (80, 3)),
            turned_lattice=random.integers(0, 3, (60, 3)) @ rotation(1),
            prism=np.concatenate([circle, circle + [0, 0, 1]]) @ rotation(2),
            double_cone=np.concatenate([circle, [[0, 0, 1], [0, 0, -1], [0, 0, .5]]]),
            sliver=random.random((40, 3)) * [1, 1e-3, 1e-6] @ rotation(3),
            far=random.random((40, 3)) + [900, -20, 5000], small=random.random((40, 3)) * 1e-3)
        for name, points in sets.items():
            for shape in ('hull', 'obb', 'aabb'):
                with self.subTest(points=name, shape=shape):
                    self.one(cloud(points), parts='model', shape=shape)

    def test_flat_and_thin_parts_get_a_minimum_thickness(self):
        random = np.random.default_rng(6)
        sheet = np.c_[random.random((30, 2)), np.zeros(30)]
        line = np.outer(np.linspace(0, 1, 5), [1, 2, 3])
        for name, points in dict(sheet=sheet, turned=sheet @ rotation(4) + 7, line=line, point=[[1, 2, 3]] * 3).items():
            for shape in ('hull', 'obb', 'aabb'):
                with self.subTest(points=name, shape=shape):
                    proxy, record = self.one(cloud(points), min_thickness_m=.01, shape=shape, parts='model')
                    self.assertTrue(record['thickened'])
                    center = proxy.positions - proxy.positions.mean(axis=0)
                    thinnest = np.ptp(center @ np.linalg.svd(center)[2][2])
                    self.assertGreaterEqual(thinnest, .01 - 1e-5)
                    if name in ('sheet', 'point'):
                        self.assertLess(thinnest, .011)
        # A thin plate above the limit keeps its real size.
        _, record = self.one(box('plate', (1, .02, 1)), min_thickness_m=.01)
        self.assertFalse(record['thickened'])
        self.assertAlmostEqual(record['volume'], .02, places=6)
        # Far away, coordinates are coarser than the wanted thickness.
        self.assertTrue(self.one(cloud(sheet + 1e5))[1]['thickened'])

    def test_boxes_fit_tightly(self):
        turn = rotation(8)
        mesh = Mesh('beam', (CUBE * [3, 1, .5]) @ turn + [1, 2, 3], CUBE_FACES)
        proxy, record = self.one(mesh, shape='obb')
        self.assertEqual((len(proxy.positions), len(proxy.triangles)), (8, 12))
        self.assertTrue(1.5 <= record['volume'] < 1.5001)
        for seed in range(12):  # Rounded box corners must not cut into the hull.
            beam = Mesh('beam', (CUBE * [3, 1, .5]) @ rotation(seed) + [1, 2, 3], CUBE_FACES)
            self.assertTrue(encloses(self.one(beam, shape='obb')[0], planes(self.one(beam)[0])[1]))
        proxy, record = self.one(mesh, shape='aabb')
        np.testing.assert_allclose(np.ptp(proxy.positions, axis=0), np.ptp(mesh.positions, axis=0), atol=1e-5)
        self.assertAlmostEqual(record['volume'], float(np.prod(np.ptp(mesh.positions, axis=0))), places=4)
        # The oriented box is never larger than the axis-aligned one.
        self.assertAlmostEqual(self.one(box('crate'), shape='obb')[1]['volume'], 1, places=12)

    def test_same_input_gives_the_same_result(self):
        mesh = cloud(np.random.default_rng(9).normal(size=(200, 3)))
        first, second = (generate_colliders(geometry(mesh), parts='model') for _ in range(2))
        self.assertEqual(first.record, second.record)
        np.testing.assert_array_equal(first.geometry.meshes[0].triangles, second.geometry.meshes[0].triangles)


class PartTests(ColliderCase):
    def test_every_separate_surface_gets_its_own_proxy(self):
        mesh = join('gear box', box('a'), box('b', (1, 2, 1), (5, 0, 0)), box('c', (1, 1, 3), (0, 9, 0)))
        for source in (mesh, facets(mesh)):
            result = generate_colliders(geometry(source))
            self.assertEqual([item.id for item in result.geometry.meshes],
                             ['gear-box_1_col', 'gear-box_2_col', 'gear-box_3_col'])
            record = result.record
            self.assertEqual(record['hull_count'], 3)
            np.testing.assert_allclose([part['volume'] for part in record['colliders']], [1, 2, 3], rtol=1e-5)
            for part, proxy, points in zip(record['colliders'], result.geometry.meshes,
                                           np.split(source.positions, 3)):
                self.assertEqual(part['source_meshes'], ['gear box'])
                self.assert_proxy(proxy, part, points)
        self.assertAlmostEqual(record['volume'], 6, places=4)
        self.assertAlmostEqual(record['mass_kg'], 6000, places=1)

    def test_facets_with_slightly_different_corners_stay_connected(self):
        parts = [primitive('sphere', {'segments': 12, 'rings': 8}).geometry().meshes[0] for _ in range(2)]
        parts[1].positions = parts[1].positions + [1.5, 0, 0]
        source = facets(join('balls', *parts))
        # Small enough for the grid to be finer than the rounding of a text file.
        source.positions = source.positions * .05
        source.positions += np.random.default_rng(3).uniform(-3e-7, 3e-7, source.positions.shape)
        self.assertGreater(len(np.unique(colliders._on_grid(source.positions, 1e-4)[0], axis=0)), 2 * 86)
        result = generate_colliders(geometry(source))
        self.assertEqual(result.record['hull_count'], 2)
        for proxy, part, points in zip(result.geometry.meshes, result.record['colliders'],
                                       np.split(source.positions, 2)):
            self.assert_proxy(proxy, part, points)
            self.assertIsNone(part['source_volume'])

    def test_surfaces_that_touch_at_one_corner_are_one_part(self):
        random = np.random.default_rng(4)
        for _ in range(60):
            corner, arms = random.random(3), random.normal(size=(4, 3))
            for gap, count in ((5e-7, 1), (1e-3, 2)):
                other = corner + random.choice([-gap, gap], 3)
                points = np.array([corner, corner + arms[0], corner + arms[1], other, other + arms[2], other + arms[3]])
                touching = Mesh('pair', points, np.arange(6).reshape(2, 3))
                self.assertEqual(generate_colliders(geometry(touching)).record['hull_count'], count)

    def test_total_inertia_of_two_halves_is_that_of_the_whole(self):
        halves = join('bar', box('a', (1, 1, 1)), box('b', (1, 1, 1), (1.5, 0, 0)))
        record = generate_colliders(geometry(halves)).record
        np.testing.assert_allclose(record['center_of_mass'], [1.25, .5, .5], atol=1e-12)
        each, offset = 1000 / 6, 2 * 1000 * .75**2
        np.testing.assert_allclose(record['inertia_approx'], np.diag([2 * each] + [2 * each + offset] * 2), atol=1e-9)

    def test_objects_with_several_materials_stay_together(self):
        whole = box('whole')
        lid = Mesh('crate-0', whole.positions, whole.triangles[:5], name='crate', source_node=4)
        body = Mesh('crate-1', whole.positions, whole.triangles[5:], material=1, name='crate', source_node=4)
        other = box('crate-2', at=(3, 0, 0), name='crate', source_node=7)
        for parts in ('component', 'object'):
            record = generate_colliders(geometry(lid, body, other), parts=parts).record
            self.assertEqual([part['id'] for part in record['colliders']], ['crate_col', 'crate-2_col'])
            self.assertEqual([part['source_meshes'] for part in record['colliders']],
                             [['crate-0', 'crate-1'], ['crate-2']])
            self.assertEqual([round(part['source_volume'], 9) for part in record['colliders']], [1, 1])
        loose = join('loose', box('a'), box('b', at=(3, 0, 0)))
        self.assertEqual(generate_colliders(geometry(loose)).record['hull_count'], 2)
        self.assertEqual(self.one(loose, parts='object')[1]['volume'], 4)
        record = generate_colliders(geometry(lid, body, other), parts='model').record
        self.assertEqual([(part['id'], part['volume']) for part in record['colliders']], [('model_col', 4)])

    def test_unused_points_do_not_widen_a_proxy(self):
        mesh = box('crate')
        mesh.positions = np.concatenate([[[50, 50, 50]], mesh.positions])
        mesh.triangles = mesh.triangles + 1
        self.assertAlmostEqual(self.one(mesh)[1]['volume'], 1, places=9)

    def test_too_many_parts_are_refused(self):
        many = join('screws', *(box('s', (.1, .1, .1), (i, 0, 0)) for i in range(65)))
        report = self.refuses('MODEL3D_COLLIDER_COUNT', lambda: generate_colliders(geometry(many)))
        self.assertEqual(report['expected'], 64)
        self.assertEqual(generate_colliders(geometry(many), parts='object').record['hull_count'], 1)


class PhysicsTests(ColliderCase):
    def world(self, fields):
        world = json.loads((ROOT / 'examples/physics-3d/contracts-world.json').read_text(encoding='utf-8'))
        world['assets'].append(dict(id='part', version='1.0.0', path='assets/part.glb', sha256='0' * 64,
                                    kind='geometry'))
        body = next(item for item in world['bodies'] if item['mode'] == 'dynamic')
        body.update(json.loads(json.dumps(fields)))
        return validate_contract(world)

    def test_proxies_are_valid_dynamic_bodies(self):
        two = join('two', box('a'), box('b', (1, 2, 1), (5, 0, 0)))
        flat = cloud(np.c_[np.random.default_rng(1).random((20, 2)), np.zeros(20)], 'flat')
        ball = primitive('sphere', {}).geometry().meshes[0]
        for mesh, kind in ((two, 'compound'), (flat, 'convex-hull'), (ball, 'convex-hull')):
            for shape in ('hull', 'obb'):
                with self.subTest(mesh=mesh.id, shape=shape):
                    result = generate_colliders(geometry(mesh), shape=shape)
                    fields = physics_body(result, asset='part', material='rubber')
                    self.assertEqual(fields['colliders'][0]['shape']['type'], kind)
                    self.assertEqual(fields['mass']['kilograms'], result.record['mass_kg'])
                    self.world(fields)
        children = physics_body(generate_colliders(geometry(two)), asset='part')['colliders'][0]['shape']['children']
        self.assertEqual([len(child['shape']['vertices']) for child in children], [8, 8])

    def test_a_refusal_carries_no_rejected_value(self):
        result = generate_colliders(geometry(box('crate')))
        with self.assertRaises(RigError) as caught:
            physics_body(result, asset='secret/name')
        self.assertEqual(caught.exception.report['code'], 'MODEL3D_COLLIDER_PHYSICS')
        self.assertIsNone(caught.exception.__context__)
        self.assertNotIn('secret', json.dumps(caught.exception.report))
        self.refuses('MODEL3D_COLLIDER_INPUT', lambda: physics_body(result.record, asset='part'))


class RefusalTests(ColliderCase):
    def test_bad_settings_and_inputs_are_refused(self):
        source = geometry(box('crate'))
        for options in (dict(parts='other'), dict(shape='ball'), dict(min_thickness_m=0), dict(min_thickness_m=2),
                        dict(min_thickness_m=float('nan')), dict(density_kg_m3=0), dict(density_kg_m3=True),
                        dict(density_kg_m3=float('inf')), dict(density_kg_m3='1')):
            with self.subTest(options=options):
                self.refuses('MODEL3D_COLLIDER_POLICY', lambda: generate_colliders(source, **options))
        self.refuses('MODEL3D_COLLIDER_INPUT', lambda: generate_colliders(source.meshes[0]))
        self.refuses('RIG_LIMIT_MEMORY', lambda: generate_colliders(source, limits=dict(memory_bytes=5000)))
        self.refuses('MODEL3D_COLLIDER_NUMERIC', lambda: generate_colliders(geometry(box('far', at=(2e6, 0, 0)))))
        with mock.patch.object(colliders, 'MAX_VERTICES', 7):
            self.refuses('MODEL3D_COLLIDER_SIZE', lambda: generate_colliders(source))
        source.meshes[0].morphs = {'smile': {'POSITION': np.zeros((8, 3))}}
        self.refuses('MODEL3D_COLLIDER_MOVING', lambda: generate_colliders(source))


class PublishTests(ColliderCase):
    @classmethod
    def setUpClass(cls):
        cls.source = geometry(join('two', box('a'), box('b', (1, 2, 1), (5, 0, 0))),
                              cloud(np.random.default_rng(2).normal(size=(40, 3)), 'rock'))
        cls.result = generate_colliders(cls.source, parts='object')

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def invoke(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = colliders.main([str(item) for item in arguments])
        return code, json.loads(out.getvalue() or err.getvalue())

    def fails(self, code, *arguments):
        status, result = self.invoke(*arguments)
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code))
        self.assertNotIn(self.root.name, json.dumps(result))

    def test_command_writes_hash_bound_files_that_read_back_exactly(self):
        export_mesh(self.source, self.root / 'first')
        source = self.root / 'first/model.glb'
        for format in ('glb', 'obj'):
            out = self.root / format
            code, record = self.invoke('--file', source, '--destination', out, '--parts', 'object',
                                       '--format', format, '--material', 'steel')
            self.assertEqual(code, 0)
            self.assertEqual(json.loads((out / 'colliders.json').read_text(encoding='utf-8')), record)
            self.assertEqual(record['source'], dict(name='model.glb', bytes=source.stat().st_size,
                                                    sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
            for item in (record['model'], record['physics']):
                data = (out / item['path']).read_bytes()
                self.assertEqual((item['bytes'], item['sha256']), (len(data), hashlib.sha256(data).hexdigest()))
            decoded = load_character_model(out / record['model']['path']).geometry
            body = json.loads((out / 'physics.json').read_text(encoding='utf-8'))
            shapes = [child['shape'] for child in body['colliders'][0]['shape']['children']]
            self.assertEqual((body['colliders'][0]['material'], shapes[0]['source']), ('steel', 'model'))
            self.assertEqual(len(decoded.meshes), record['hull_count'])
            for mesh, part, shape, original in zip(decoded.meshes, record['colliders'], shapes, self.source.meshes):
                self.assertTrue(mesh.name.endswith('_col'))
                self.assertEqual(mesh.name, part['id'])
                if format == 'glb':
                    np.testing.assert_array_equal(mesh.positions, shape['vertices'])
                    np.testing.assert_array_equal(mesh.triangles, shape['triangles'])
                self.assert_proxy(mesh, part, original.positions)

    def test_command_fails_early_and_without_local_paths(self):
        export_mesh(self.source, self.root / 'first')
        source = self.root / 'first/model.glb'
        with mock.patch.object(colliders, 'generate_colliders', side_effect=AssertionError('started too early')):
            self.fails('MODEL3D_EXPORT_EXISTS', '--file', source, '--destination', self.root / 'first')
            self.fails('MODEL3D_IO', '--file', source, '--destination', self.root / 'missing/out')
            self.fails('MODEL3D_COLLIDER_POLICY', '--file', source, '--destination', self.root / 'out', '--id', '../up')
            self.fails('RIG_SOURCE', '--file', self.root / 'missing.glb', '--destination', self.root / 'out')
            rigged = ROOT / 'examples/rig-3d/humanoid/exports/character.glb'
            self.fails('MODEL3D_COLLIDER_MOVING', '--file', rigged, '--destination', self.root / 'out')
        with mock.patch.object(colliders, 'generate_colliders', side_effect=ImportError("No module named 'PIL'")):
            self.fails('MODEL3D_DEPENDENCY', '--file', source, '--destination', self.root / 'out')
        self.fails('MODEL3D_COLLIDER_PHYSICS', '--file', source, '--destination', self.root / 'out',
                   '--material', 'a b')
        with mock.patch.object(colliders, 'validate_colliders', side_effect=RigError('MODEL3D_COLLIDER_RECORD', 'x')):
            self.fails('MODEL3D_COLLIDER_RECORD', '--file', source, '--destination', self.root / 'out')
        self.assertEqual([item.name for item in self.root.iterdir()], ['first'])

    def test_export_errors_hold_no_local_path_anywhere(self):
        for error in (None, OSError, RuntimeError):
            destination = self.root / ('missing/out' if error is None else 'out')
            context = contextlib.nullcontext() if error is None else mock.patch.object(
                colliders, 'export_mesh', side_effect=error(str(self.root)))
            with context, self.assertRaises(RigError) as caught:
                export_colliders(self.result, destination, name='part')
            exception = caught.exception
            self.assertEqual(exception.report['code'], 'MODEL3D_IO')
            self.assertIsNone(exception.__cause__)
            self.assertIsNone(exception.__context__)
            self.assertNotIn(self.root.name, ''.join(traceback.format_exception(exception)))
        self.assertEqual(list(self.root.iterdir()), [])
        self.refuses('MODEL3D_COLLIDER_INPUT', lambda: export_colliders(self.source, self.root / 'out', name='part'))

    def test_missing_numpy_is_reported_as_a_dependency(self):
        (self.root / 'numpy.py').write_text("raise ModuleNotFoundError('numpy')\n", encoding='utf-8')
        path = os.pathsep.join(filter(None, (str(self.root), os.environ.get('PYTHONPATH'))))
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/model3d_colliders.py'), '--file', 'a.glb',
                                 '--destination', 'b'], capture_output=True, text=True, timeout=60,
                                env=dict(os.environ, PYTHONPATH=path))
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stderr)['error']['code'], 'MODEL3D_DEPENDENCY')

    def test_record_rejects_inconsistent_claims(self):
        valid = export_colliders(self.result, self.root / 'out', name='part')
        self.assertIsNone(valid['source'])
        validate_colliders(dict(copy.deepcopy(valid), extensions=[]))

        def broken(code, change):
            record = copy.deepcopy(valid)
            change(record)
            return self.refuses(code, lambda: validate_colliders(record))

        def part(**values):
            return lambda record: record['colliders'][0].update(values)

        total, lopsided = valid['inertia_approx'], copy.deepcopy(valid['colliders'][0]['inertia_approx'])
        lopsided[1][0] += 1
        skewed = copy.deepcopy(total)
        skewed[0][1] += 1
        larger = [[2 * x for x in row] for row in total]
        for change in (lambda r: r.update(hull_count=1), lambda r: r.update(volume=1.), lambda r: r.update(mass_kg=1.),
                       lambda r: r.update(center_of_mass=[0, 0, 0]), lambda r: r.update(inertia_approx=skewed),
                       lambda r: r.update(inertia_approx=larger), lambda r: r.update(physics=r['model']),
                       part(id=valid['colliders'][1]['id']), part(vertices=9), part(triangles=14),
                       lambda r: r['settings'].update(density_kg_m3=1.), part(inertia_approx=lopsided)):
            broken('MODEL3D_COLLIDER_RECORD', change)
        for change in (part(boundary_edges=1), part(volume=0), part(source_volume=0), lambda r: r.update(colliders=[]),
                       lambda r: r['model'].update(path='../model.glb'),
                       lambda r: r['physics'].update(path='nul/physics.json'),
                       lambda r: r['settings'].update(parts='x')):
            broken('MODEL3D_COLLIDER_SCHEMA', change)
        report = broken('MODEL3D_COLLIDER_SCHEMA', lambda r: r.update({'private-key': 1}))
        self.assertNotIn('private-key', json.dumps(report))
        broken('RIG_NONFINITE', part(volume=float('nan')))


if __name__ == '__main__':
    unittest.main()
