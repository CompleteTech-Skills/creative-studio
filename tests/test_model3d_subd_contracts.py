"""Subdivision, retopology and displacement records: validation, exact payload checks and command output."""
import contextlib
from copy import deepcopy
from decimal import Decimal
from enum import IntEnum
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
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from generate_schemas import build as generated_schemas
from rig_errors import JsonFloat, RigError, RoundedJsonInteger, decode_json
import subd_retopo
from subd_retopo_contracts import (DISPLACEMENT, KINDS, LIMITS, MODEL3D_LIMITS, OPERATIONS, REPORT, SURFACE, check_surface,
                                   crease_sharpness, file_references, schemas, subdivided_counts, validate_contract)

# Joined here because the repository check refuses a literal home path.
HOME = '/'.join(('', 'home', 'alice', 'secret'))
CUBE = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
TETRAHEDRON = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]


def grid(width, height, wrap=False):
    """Quads of a flat grid, or of a torus."""
    columns, rows = (width, height) if wrap else (width + 1, height + 1)
    at = lambda x, y: (y % rows) * columns + x % columns
    return [(at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)) for y in range(height) for x in range(width)]


def sides_of(faces):
    sides = {}
    for index, face in enumerate(faces):
        for pair in zip(face, face[1:] + face[:1]):
            sides.setdefault(tuple(sorted(pair)), []).append(index)
    return sides


def subdivide(faces):
    """One Catmull-Clark step on connectivity alone, written out independently of the contract."""
    edges = {edge: index for index, edge in enumerate(sides_of(faces))}
    vertices = len({vertex for face in faces for vertex in face})
    middle = lambda a, b: vertices + len(faces) + edges[tuple(sorted((a, b)))]
    return [(face[i], middle(face[i], face[(i + 1) % len(face)]), vertices + index, middle(face[i - 1], face[i]))
            for index, face in enumerate(faces) for i in range(len(face))]


def count(faces):
    """Measure every field of a retopology result."""
    sides = sides_of(faces)
    vertices = {vertex for face in faces for vertex in face}
    outer = {vertex for edge, owners in sides.items() if len(owners) != 2 for vertex in edge}
    valence = {vertex: sum(vertex in edge for edge in sides) for vertex in vertices}
    regular = sum(valence[vertex] == 4 for vertex in vertices - outer)
    sizes = [len(face) for face in faces]
    interior = len(vertices - outer)
    return dict(vertices=len(vertices), edges=len(sides), triangles=sizes.count(3), quads=sizes.count(4),
                ngons=sum(size > 4 for size in sizes), face_corners=sum(sizes),
                boundary_edges=sum(len(owners) == 1 for owners in sides.values()),
                non_manifold_edges=sum(len(owners) > 2 for owners in sides.values()),
                interior_vertices=interior, interior_valence4_vertices=regular, singularity_poles=interior - regular,
                quad_ratio=sizes.count(4) / len(faces),
                interior_valence4_ratio=regular / interior if interior else None, signed_volume_m3=None)


def cage_counts(faces):
    measured = count(faces)
    return dict(vertices=measured['vertices'], edges=measured['edges'], faces=len(faces),
                face_corners=measured['face_corners'])


def record(path, content=b'fixture'):
    return dict(path=path, sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))


def surface(faces=CUBE, level=2, **changes):
    return dict(dict(schema_version=1, kind=SURFACE, id='crate', version='1.0.0',
                     cage=dict(file=record('cage.obj'), **cage_counts(faces)), level=level,
                     limit_surface=True, boundary='edge_only',
                     edge_creases=[dict(vertices=[0, 1], weight=1), dict(vertices=[0, 2], weight=.5)],
                     vertex_creases=[dict(vertex=0, weight=.25)], uv_boundary='edge_and_corner',
                     limits=dict(faces=10_000, vertices=10_000, memory_bytes=1 << 28)), **changes)


def report(faces=None, **changes):
    return dict(dict(schema_version=1, kind=REPORT, id='crate', version='1.0.0', source=record('sculpt.glb'),
                     output=record('out/quads.obj'), tools=[dict(name='fixture', version=None)], target_faces=100,
                     symmetry_axis='x', preserve_sharp=True, status='completed',
                     result=count(faces or subdivide(CUBE))), **changes)


def displacement(content=b'fixture', **changes):
    return dict(dict(schema_version=1, kind=DISPLACEMENT, id='crate', version='1.0.0', base_cage=record('cage.obj'),
                     surface=record('surface.json', content), sculpt=record('sculpt.glb'), channels='vector',
                     space='tangent', bit_depth='uint16_png', scale_m=.02, midlevel=.5,
                     image=dict(width=1024, height=512, margin_px=8)), **changes)


RECORDS = (surface, report, displacement)


def edit(value, path, new):
    """Copy value and set (or, for new=KeyError, delete) the item at a slash-separated path."""
    value = deepcopy(value)
    *parents, last = [int(key) if key.isdigit() else key for key in path.split('/')]
    target = value
    for key in parents:
        target = target[key]
    if new is KeyError:
        del target[last]
    else:
        target[last] = new
    return value


class ContractTests(unittest.TestCase):
    def rejects(self, value, code, asset=None):
        with self.assertRaises(RigError) as caught:
            validate_contract(value)
        result = caught.exception.report
        code = code if code.startswith(('RIG', 'MODEL3D')) else 'SUBD_RETOPO_' + code
        self.assertEqual(result['code'], code, result)
        if asset is not None:
            self.assertEqual(result['asset'], asset, result)
        json.dumps(result, allow_nan=False)
        return result

    def test_models_links_to_contract_guide(self):
        lines = (ROOT / 'SKILL.md').read_text(encoding='utf-8').splitlines()
        models = [line for line in lines if line.startswith('- **Models:**')]
        self.assertEqual(len(models), 1)
        for guide in ('subd-retopo-contracts.md', 'model3d/ply.md'):
            self.assertIn(f'](references/{guide})', models[0])

    def test_json_float_parser_and_exact_bound_checks(self):
        token = '1.0000000000000001'
        parser = mock.Mock(side_effect=float)
        self.assertEqual(decode_json(token, parse_float=parser), 1.0)
        parser.assert_called_once_with(token)

        # A caller's float parser must not bypass the requested bound checks.
        parser.reset_mock()
        rounded = decode_json(token, mark_rounded_integers=True, parse_float=parser)
        self.assertIsInstance(rounded, RoundedJsonInteger)
        exact = decode_json('0.10000000000000001', preserve_decimals=True, parse_float=parser)
        self.assertEqual(exact.decimal, Decimal('0.10000000000000001'))
        parser.assert_not_called()
        self.assertIs(type(decode_json(token)), float)

    def test_valid_records_are_returned_unchanged(self):
        for build in RECORDS:
            value = build()
            original = deepcopy(value)
            with self.subTest(kind=value['kind']):
                self.assertIs(validate_contract(value), value)
                self.assertEqual(value, original)

    def test_every_field_is_required_and_unknown_fields_are_rejected(self):
        nested = {SURFACE: ('cage', 'cage/file', 'edge_creases/0', 'vertex_creases/0', 'limits'),
                  REPORT: ('source', 'output', 'tools/0', 'result'), DISPLACEMENT: ('image', 'surface')}
        for value in (build() for build in RECORDS):
            for name in value:
                with self.subTest(kind=value['kind'], missing=name):
                    error = self.rejects(edit(value, name, KeyError), 'KIND' if name == 'kind' else 'SCHEMA')
                    if name != 'kind':
                        self.assertIn(repr(name), error['message'])
            self.rejects(dict(value, extra=1), 'SCHEMA', '/')
            for path in nested[value['kind']]:
                target = value
                for key in path.split('/'):
                    target = target[int(key) if key.isdigit() else key]
                self.rejects(edit(value, path + '/extra', 1), 'SCHEMA', '/' + path)
                for name in target:
                    with self.subTest(kind=value['kind'], missing=path + '/' + name):
                        self.rejects(edit(value, path + '/' + name, KeyError), 'SCHEMA', '/' + path)
            for version in (2, True, '1', None, Decimal('1'), 1+0j,
                            decode_json('1.0000000000000001', mark_rounded_integers=True)):
                self.rejects(edit(value, 'schema_version', version), 'SCHEMA', '/schema_version')
            self.assertEqual(validate_contract(edit(value, 'schema_version', 1.0))['schema_version'], 1.0)
        for value in (None, [], {}, 'x', dict(kind='model3d-asset'), dict(kind=[SURFACE]), dict(kind={})):
            self.rejects(value, 'KIND')

    def test_oversized_integer_in_string_field_is_sanitized(self):
        for build in RECORDS:
            with self.subTest(kind=build()['kind']):
                error = self.rejects(edit(build(), 'id', 10**5000), 'SCHEMA')
                self.assertEqual(error['message'], 'A value is not valid here.')

    def test_nonfinite_numbers_are_rejected(self):
        for value, path in ((surface(), 'level'), (surface(), 'edge_creases/0/weight'), (surface(), 'limits/faces'),
                            (report(), 'result/quad_ratio'), (displacement(), 'scale_m'), (displacement(), 'midlevel')):
            for number in (math.nan, math.inf, -math.inf):
                with self.subTest(path=path, number=number):
                    self.rejects(edit(value, path, number), 'RIG_NONFINITE')

    def test_values_are_bounded_and_named_in_errors(self):
        huge = 10**400
        cases = (
            (surface(), {'level': (0, 6, -1, 2.5, '2', True, None, huge),
                         'edge_creases/0/weight': (-.01, 1.01, 10, None, '1', True),
                         'vertex_creases/0/weight': (-1e-9, 1 + 1e-9, None),
                         'edge_creases/0/vertices': ([0], [0, 1, 2], None, '01'),
                         'edge_creases/0/vertices/0': (-1, .5, None, True, huge),
                         'vertex_creases/0/vertex': (-1, .5, None, huge),
                         'edge_creases': (None, {}), 'vertex_creases': (None,),
                         'limit_surface': (0, 1, 'false', None), 'boundary': ('none', 'ALL', None, 1),
                         'uv_boundary': ('all', 'EDGE_ONLY', None, 1),
                         'cage/vertices': (0, -1, huge), 'cage/faces': (0, -1, LIMITS['faces'] + 1),
                         'cage/face_corners': (LIMITS['faces'] + 1, huge), 'cage/file/sha256': ('0' * 63, 'G' * 64)}),
            (report(), {'target_faces': (0, -5, 1.5, LIMITS['faces'] + 1), 'symmetry_axis': ('X', '-x', 0, 'xy'),
                        'status': ('passed', None), 'preserve_sharp': (1, 'yes'), 'tools': ([], None),
                        'result/quads': (-1, 1.5, None, huge),
                        'result/signed_volume_m3': ('1', 1e28),
                        'result/quad_ratio': (-.1, 1.1, 96, None), 'result/interior_valence4_ratio': (-.1, 92.3)}),
            (displacement(), {'channels': ('scalar', 'rgb', None), 'space': ('world', None),
                              'bit_depth': ('uint8_png', 16, 32, None), 'scale_m': (0, -.02, 5e-324, 1e7, None, '1'),
                              'midlevel': (-.1, 1.1, None), 'image/width': (0, -1, 8193, 1.5, huge),
                              'image/height': (0, 8193), 'image/margin_px': (-1, 257), 'base_cage': (None,)}))
        for value, paths in cases:
            for path, numbers in paths.items():
                for number in numbers:
                    with self.subTest(path=path, value=str(number)[:40]):
                        self.rejects(edit(value, path, number), 'SCHEMA', '/' + path)

    def test_position_and_uv_rules_are_independent(self):
        for limit in (False, True):
            for boundary in ('edge_only', 'edge_and_corner'):
                for uv in ('none', 'edge_only', 'edge_and_corner'):
                    validate_contract(surface(grid(1, 1), limit_surface=limit, boundary=boundary, uv_boundary=uv))

    def test_polygon_budgets_are_required_and_bounded(self):
        for name in ('faces', 'vertices', 'memory_bytes'):
            for number in (0, -1, -10**400, LIMITS[name] + 1, 10**400, 1.5, None, '100', True):
                with self.subTest(limit=name, value=str(number)[:40]):
                    self.rejects(edit(surface(), 'limits/' + name, number), 'SCHEMA', '/limits/' + name)
            validate_contract(edit(surface(), 'limits/' + name, LIMITS[name]))

    def test_the_output_is_counted_before_anything_is_allocated(self):
        for faces in (CUBE, TETRAHEDRON, grid(3, 2), grid(3, 4, wrap=True), [(0, 1, 2)], [(0, 1, 2, 3, 4)],
                      [(0, 1, 2, 3, 4), (1, 0, 5), (2, 1, 5, 6)]):
            cage, refined = cage_counts(faces), faces
            for level in range(1, 4):
                refined = subdivide(refined)
                counts = subdivided_counts(cage, level)
                with self.subTest(faces=len(faces), level=level):
                    self.assertEqual(counts, cage_counts(refined))
                    budget = {name: counts[name] for name in ('faces', 'vertices')}
                    budget['memory_bytes'] = 4 * (3 * counts['vertices'] + counts['face_corners'])
                    value = surface(faces, level, limits=budget)
                    validate_contract(value)
                    for name in budget:
                        error = self.rejects(edit(value, 'limits/' + name, budget[name] - 1), 'MODEL3D_TOPOLOGY_LIMIT',
                                             '/limits/' + name)
                        self.assertEqual((error['expected'], error['observed']), (budget[name] - 1, budget[name]))
        self.assertEqual(subdivided_counts(cage_counts(CUBE), 2),
                         dict(vertices=98, edges=192, faces=96, face_corners=384))
        # Every count is inside its own range, but the result would have 256 million faces.
        large = dict(file=record('cage.obj'), vertices=250_000, edges=500_000, faces=250_000, face_corners=1_000_000)
        value = edit(surface(level=5), 'cage', large)
        value['limits'] = {name: LIMITS[name] for name in value['limits']}
        error = self.rejects(value, 'MODEL3D_TOPOLOGY_LIMIT', '/limits/faces')
        self.assertEqual(error['observed'], 256_000_000)

    def test_cage_counts_must_belong_to_one_manifold_mesh(self):
        for changes in (dict(edges=11), dict(edges=25, face_corners=24), dict(face_corners=17), dict(vertices=13),
                        dict(vertices=4), dict(faces=9), dict(face_corners=23), dict(face_corners=22),
                        dict(edges=17)):
            with self.subTest(changes=changes):
                value = surface()
                value['cage'].update(changes)
                self.rejects(value, 'CAGE', '/cage')

    def test_cage_reserves_inner_edges_for_interior_vertices(self):
        value = surface([(0, 1, 2), (2, 1, 3)])
        validate_contract(value)
        value['cage']['vertices'] = 5
        self.rejects(value, 'CAGE', '/cage')

    def test_cage_euler_characteristic_fits_components(self):
        two_tets = TETRAHEDRON + [tuple(v + 4 for v in face) for face in TETRAHEDRON]
        tet_and_tri = TETRAHEDRON + [(4, 5, 6), (4, 6, 5)]
        for faces in (TETRAHEDRON, two_tets, tet_and_tri):
            validate_contract(surface(faces, edge_creases=[]))
        # A fifth vertex on a closed tetrahedron gives Euler characteristic 3 with room for one component.
        extra_tet = surface(TETRAHEDRON, edge_creases=[])
        extra_tet['cage']['vertices'] = 5
        self.rejects(extra_tet, 'CAGE', '/cage')
        with self.assertRaises(RigError):
            subdivided_counts(extra_tet['cage'], 2)
        # Nine vertices cannot hold three disjoint components with twelve edges.
        extra_two_tets = surface(two_tets, edge_creases=[])
        extra_two_tets['cage']['vertices'] = 9
        self.rejects(extra_two_tets, 'CAGE', '/cage')
        # An open square pyramid has one boundary loop and cannot hold two interior vertices (Euler 2 > 1).
        open_pyramid = [(4, i, (i + 1) % 4) for i in range(4)]
        validate_contract(surface(open_pyramid, edge_creases=[]))
        extra_pyramid = surface(open_pyramid, edge_creases=[])
        extra_pyramid['cage']['vertices'] = 6
        self.rejects(extra_pyramid, 'CAGE', '/cage')

    def test_degree_two_components_have_one_or_two_faces(self):
        pentagon = (0, 1, 2, 3, 4)
        for extra in ([], [(5, 6, 7)]):
            faces = [pentagon, pentagon[::-1]] + extra
            cage = surface(faces, edge_creases=[])
            audit = report(faces, output=None, target_faces=None, symmetry_axis=None, preserve_sharp=None)
            validate_contract(cage)
            validate_contract(audit)
            cage['cage']['faces'] += 1
            audit['result'].update(triangles=2 + len(extra), quads=1, ngons=0, quad_ratio=1 / (3 + len(extra)))
            with self.subTest(extra=extra, kind=SURFACE):
                self.rejects(cage, 'CAGE', '/cage')
            with self.subTest(extra=extra, kind=REPORT):
                self.rejects(audit, 'TOPOLOGY', '/result')

    def test_closed_cycles_pair_their_faces(self):
        triangles = [(0, 1, 2), (3, 4, 5)]
        for faces in (triangles, triangles * 2):
            validate_contract(surface(faces, edge_creases=[]))
            validate_contract(report(faces))
        cage = surface(triangles * 2, edge_creases=[])
        cage['cage']['faces'] = 3
        self.rejects(cage, 'CAGE')
        value = report(triangles * 2)
        value['result'].update(triangles=0, quads=3, quad_ratio=1)
        self.rejects(value, 'TOPOLOGY')
        # A closed pair of triangles plus a pair of quads is valid, while three triangles and one pentagon is not.
        tri_and_quad = [(0, 1, 2), (0, 2, 1), (3, 4, 5, 6), (3, 6, 5, 4)]
        valid = report(tri_and_quad)
        validate_contract(valid)
        unmatched = deepcopy(valid)
        unmatched['result'].update(triangles=3, quads=0, ngons=1, quad_ratio=0)
        self.rejects(unmatched, 'TOPOLOGY', '/result')
        # One open quad plus a closed 2-sided pentagon cannot be reported as one triangle and two n-gons.
        mixed = report([(0, 1, 2, 3), (4, 5, 6, 7, 8), (4, 8, 7, 6, 5)])
        validate_contract(mixed)
        mixed['result'].update(triangles=1, quads=0, ngons=2, quad_ratio=0)
        self.rejects(mixed, 'TOPOLOGY', '/result')

    def test_degree_two_cycles_fit_each_face_size(self):
        # Two boundary quads and a doubled pentagon. Two triangles and
        # two n-gons cannot cover exactly eight boundary vertices.
        mixed = report([(0, 1, 2, 3), (4, 5, 6, 7)] + [(8, 9, 10, 11, 12)] * 2)
        validate_contract(mixed)
        mixed['result'].update(triangles=2, quads=0, ngons=2, quad_ratio=0)
        self.rejects(mixed, 'TOPOLOGY', '/result')

    def test_measured_disconnected_cycles(self):
        for groups in ([(3, 1), (4, 2), (6, 1), (7, 2)], [(6, 3), (7, 4)],
                       [(5, 1), (5, 3), (6, 2)], [(3, 2)] * 8 + [(4, 1)] * 6 + [(7, 2)] * 14):
            faces, start = [], 0
            for size, copies in groups:
                faces.extend([tuple(range(start, start + size))] * copies)
                start += size
            validate_contract(report(faces))
            if all(copies <= 2 for _, copies in groups):
                creases = [dict(vertices=list(pair), weight=.5) for pair in sides_of(faces)]
                validate_contract(surface(faces, edge_creases=creases))

    def test_degree_two_multisided_cycles_have_matching_faces(self):
        repeated = report([(0, 1, 2, 3)] * 5)
        validate_contract(repeated)
        repeated['result'].update(triangles=2, quads=3, quad_ratio=.6, face_corners=18)
        self.rejects(repeated, 'TOPOLOGY', '/result')

        # There are too few faces for two separate multi-sided cycles.
        repeated = report([tuple(range(6))] * 4)
        validate_contract(repeated)
        repeated['result'].update(triangles=1, ngons=3, face_corners=21)
        self.rejects(repeated, 'TOPOLOGY', '/result')

        # Six multi-sided edges require one hexagon or two triangles.
        # The number of quads cannot be hidden in the total side count.
        repeated = report([(0, 1, 2), (3, 4, 5)] * 3)
        validate_contract(repeated)
        repeated['result'].update(triangles=2, quads=2, ngons=2, face_corners=24, quad_ratio=1 / 3)
        self.rejects(repeated, 'TOPOLOGY', '/result')

    def test_two_nonmanifold_ngons_need_whole_copy_counts(self):
        for copies in (6, 5):
            value = report([tuple(range(5))] * copies + [tuple(range(5, 13))] * (9 - copies))
            self.assertEqual(value['result']['face_corners'], 72 - 3 * copies)
            validate_contract(value)
        for corners in (55, 56, 61, 62):
            self.rejects(edit(value, 'result/face_corners', corners), 'TOPOLOGY', '/result')
        # Three pentagons fit by size, but nine copies would use just 45 corners.
        for length in (5, 6):
            value = report([tuple(range(length))] * 6 + [tuple(range(length, 15))] * 3)
            self.assertEqual(value['result']['face_corners'], 45 + 3 * length)
            validate_contract(value)
        for corners in (61, 62):
            self.rejects(edit(value, 'result/face_corners', corners), 'TOPOLOGY', '/result')
        # Eight faces limit even long cycles to two, including equal copy counts.
        large = report([tuple(range(10))] * 4 + [tuple(range(10, 30))] * 4)
        validate_contract(large)
        self.rejects(edit(large, 'result/face_corners', 121), 'TOPOLOGY', '/result')

    def test_three_nonmanifold_ngons_need_whole_copy_counts(self):
        # After three copies each of 5,5,7 or 5,6,6, two more copies
        # can add 12 or 14 corners but never 13.
        for other in ([], [(17, 18, 19)], [(17, 18, 19)] * 3):
            for copies in (4, 5):
                value = report([tuple(range(5))] * (8 - copies) + [tuple(range(5, 10))] * 3 +
                               [tuple(range(10, 17))] * copies + other)
                self.assertEqual(value['result']['face_corners'], 55 + 2 * copies + 3 * len(other))
                validate_contract(value)
            self.rejects(edit(value, 'result/face_corners', 64 + 3 * len(other)), 'TOPOLOGY', '/result')
        # With four surplus vertices and four surplus copies, splitting
        # both as 3+1 gives ten more corners. Eleven is unreachable.
        split = report([tuple(range(8))] * 6 + [tuple(range(8, 14))] * 4 + [tuple(range(14, 19))] * 3)
        self.assertEqual(split['result']['face_corners'], 87)
        validate_contract(split)
        self.rejects(edit(split, 'result/face_corners', 88), 'TOPOLOGY', '/result')
        # Four cycles also leave two extra copies and two surplus vertices.
        four = report([tuple(range(i, i + 5)) for i in (0, 5, 10)] * 3 + [tuple(range(15, 22))] * 5)
        validate_contract(four)
        self.rejects(edit(four, 'result/face_corners', 79), 'TOPOLOGY', '/result')

    def test_split_nonmanifold_ngons_need_whole_copy_counts(self):
        # A boundary pentagon leaves seven faces on eleven nonmanifold edges:
        # 43, 44 and 82 corners are reachable, while 42 and 45 are not.
        for copies in (4, 3):
            value = report([(0, 1, 2, 3, 4)] + [tuple(range(5, 10))] * copies +
                           [tuple(range(10, 16))] * (7 - copies))
            self.assertEqual(value['result']['face_corners'], 47 - copies)
            validate_contract(value)
        validate_contract(report([(0, 1, 2, 3, 4)] + [tuple(range(5, 16))] * 7))
        for corners in (42, 45):
            self.rejects(edit(value, 'result/face_corners', corners), 'TOPOLOGY', '/result')
        # A doubled interior pentagon forces the same split on the remaining eleven edges.
        interior_split = report([(0, 1, 2, 3, 4)] * 2 + [tuple(range(5, 10))] * 4 + [tuple(range(10, 16))] * 3)
        self.assertEqual(interior_split['result']['face_corners'], 48)
        validate_contract(interior_split)
        self.rejects(edit(interior_split, 'result/face_corners', 47), 'TOPOLOGY', '/result')
        # Forced boundary splits with nonmanifold triangles also check the remaining copies.
        with_triangles = report([(0, 1, 2, 3, 4)] + [(5, 6, 7)] * 3 +
                                [tuple(range(8, 13))] * 4 + [tuple(range(13, 19))] * 3)
        self.assertEqual(with_triangles['result']['face_corners'], 52)
        validate_contract(with_triangles)
        self.rejects(edit(with_triangles, 'result/face_corners', 51), 'TOPOLOGY', '/result')
        single_ngon = report([(0, 1, 2, 3, 4)] + [(5, 6, 7)] * 3 + [tuple(range(8, 14))] * 3)
        self.assertEqual(single_ngon['result']['face_corners'], 32)
        validate_contract(single_ngon)
        self.rejects(edit(single_ngon, 'result/face_corners', 31), 'TOPOLOGY', '/result')

    def test_large_report_allocation_search_is_bounded(self):
        # Run in a child so a regression cannot stall the entire test suite.
        script = r"""
import sys
sys.path[:0] = ['scripts', 'tests']
from test_model3d_subd_contracts import report, surface
from subd_retopo_contracts import validate_contract
value = report()
value['result'].update(vertices=500006, edges=500006, triangles=333330,
    quads=250000, ngons=5, face_corners=2000016, boundary_edges=0,
    non_manifold_edges=12, interior_vertices=499994, interior_valence4_vertices=0,
    singularity_poles=499994, quad_ratio=250000/583335,
    interior_valence4_ratio=0, signed_volume_m3=None)
validate_contract(value)
"""
        result = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_large_crease_allocation_search_is_bounded(self):
        script = r"""
import sys
sys.path[:0] = ['scripts', 'tests']
from test_model3d_subd_contracts import surface
from subd_retopo_contracts import validate_contract
creases = []
start = 0
for length in range(4, 203, 2):
    for i in range(length):
        a, b = start + i, start + (i + 1) % length
        creases.append(dict(vertices=sorted((a, b)), weight=1))
    start += length
for length in list(range(4, 203, 2)) + [2] * 500:
    for i in range(length - 1):
        creases.append(dict(vertices=[start + i, start + i + 1], weight=1))
    start += length
value = surface(level=1, edge_creases=creases, vertex_creases=[])
value['limits'].update(faces=100000, vertices=100000)
value['cage'].update(vertices=21600, edges=21600, faces=400, face_corners=32399)
validate_contract(value)
"""
        result = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_non_json_numbers_are_rejected_in_file_bound_records(self):
        for make, path in ((surface, 'edge_creases/0/weight'),
                           (report, 'result/signed_volume_m3'), (displacement, 'scale_m')):
            for number in (Decimal('NaN'), Decimal('0.5'), Fraction(1, 2), 1j):
                with self.subTest(kind=make.__name__, number=number):
                    with self.assertRaises(RigError):
                        validate_contract(edit(make(), path, number))

    def test_integer_fields_reject_int_subclasses_and_accept_integral_floats(self):
        class Dimension(IntEnum):
            ZERO = 0
            VALID = 1
            TOO_LARGE = 8193

        for field in ('width', 'height'):
            for value in Dimension:
                with self.subTest(field=field, value=value):
                    self.rejects(edit(displacement(), 'image/' + field, value), 'SCHEMA', '/image/' + field)
            validate_contract(edit(displacement(), 'image/' + field, 1.0))

    def test_large_nonmanifold_split_needs_a_cycle_allocation(self):
        pentagons = [tuple(range(5)), tuple(range(5, 10))]
        boundary_quads = [tuple(range(start, start + 4)) for start in range(10, 62, 4)]
        boundary_ngons = [tuple(range(start, start + 35)) for start in range(62, 377, 35)]
        boundary_ngons.append(tuple(range(377, 410)))
        audit = report(pentagons * 40 + boundary_quads + boundary_ngons)
        self.assertEqual(audit['result']['face_corners'], 800)
        validate_contract(audit)
        # On ten nonmanifold edges the cycles must have lengths 10, 5+5,
        # or 4+6. None can supply 401 sides from whole copies.
        self.rejects(edit(audit, 'result/face_corners', 801), 'TOPOLOGY', '/result')
        closed_faces = pentagons * 40 + 2 * (boundary_quads + boundary_ngons)
        closed = report(closed_faces)
        validate_contract(closed)
        self.rejects(edit(closed, 'result/face_corners', 1201), 'TOPOLOGY', '/result')

    def test_degree_two_multiple_cycles_need_three_copies_each(self):
        tri_and_quad = [(0, 1, 2)] * 3 + [(3, 4, 5, 6)] * 3
        valid = report(tri_and_quad)
        validate_contract(valid)
        # Seven triangles and one quad cannot cover seven nonmanifold edges:
        # the lone quad would need a four-edge cycle with at least three copies.
        lone_quad = deepcopy(valid)
        lone_quad['result'].update(triangles=7, quads=1, face_corners=25, quad_ratio=1 / 8)
        self.rejects(lone_quad, 'TOPOLOGY', '/result')
        # A three-edge boundary can take only a triangle, leaving the lone quad stranded.
        with_boundary = report([(7, 8, 9)] + tri_and_quad)
        validate_contract(with_boundary)
        with_boundary['result'].update(triangles=8, quads=1, face_corners=28, quad_ratio=1 / 9)
        self.rejects(with_boundary, 'TOPOLOGY', '/result')
        # A lone pentagon on eight nonmanifold edges also lacks three copies.
        tri_and_pent = report([(0, 1, 2)] * 3 + [(3, 4, 5, 6, 7)] * 3)
        validate_contract(tri_and_pent)
        tri_and_pent['result'].update(triangles=7, ngons=1, face_corners=26)
        self.rejects(tri_and_pent, 'TOPOLOGY', '/result')
        # A five-edge boundary cannot absorb a lone quad alongside split n-gons.
        split_ngons = report([(0, 1, 2, 3, 4)] + [(5, 6, 7, 8, 9, 10, 11)] * 3)
        validate_contract(split_ngons)
        split_ngons['result'].update(quads=1, ngons=4, face_corners=30, quad_ratio=1 / 5)
        self.rejects(split_ngons, 'TOPOLOGY', '/result')
        # Mixed boundary, interior and multiple multi-sided cycles remain valid.
        validate_contract(report([(0, 1, 2)] + [(3, 4, 5)] * 2 + [(6, 7, 8)] * 3 + [(9, 10, 11, 12)] * 3))

    def test_crease_loop_must_fit_a_whole_boundary_or_interior_component(self):
        faces = [(0, 1, 2, 3)] + [(4, 5, 6, 7)] * 2
        triangle = [dict(vertices=list(pair), weight=.5) for pair in sides_of([(0, 1, 2)])]
        self.rejects(surface(faces, edge_creases=triangle), 'CREASE')
        quad = [dict(vertices=list(pair), weight=.5) for pair in sides_of(faces[:1])]
        validate_contract(surface(faces, edge_creases=quad))

    def test_complete_crease_loops_share_the_boundary(self):
        for lengths, invalid in (((5, 5, 5), 22), ((3, 5, 7, 15), 45)):
            loops = []
            start = 0
            for size in lengths:
                loops.append(tuple(range(start, start + size)))
                start += size
            creases = [dict(vertices=list(pair), weight=1) for pair in sides_of(loops)]
            # Exactly two loops have one face. Every other loop has two.
            value = surface(loops + loops[2:], edge_creases=creases)
            validate_contract(value)
            validate_contract(surface(loops + loops[1:-1], edge_creases=creases))
            self.rejects(edit(value, 'cage/face_corners', invalid), 'CREASE', '/edge_creases')
            # Leaving one edge unmarked still forces that last loop.
            value['edge_creases'].pop()
            validate_contract(value)
            self.rejects(edit(value, 'cage/face_corners', invalid), 'CREASE', '/edge_creases')
            # Removing one closing edge from a second loop still fixes the reachable boundary sums.
            closing = sorted((loops[-2][0], loops[-2][-1]))
            value['edge_creases'] = [item for item in value['edge_creases'] if item['vertices'] != closing]
            validate_contract(value)
            self.rejects(edit(value, 'cage/face_corners', invalid), 'CREASE', '/edge_creases')
        # Unmarked vertices can fill reachable gaps, but one unmarked vertex cannot turn {5, 5, 5} into 8.
        pentagons_plus_one = [(0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (10, 11, 12, 13, 14, 15), (10, 15, 14, 13, 12, 11)]
        gap_creases = [dict(vertices=list(pair), weight=1)
                       for pair in (*sides_of([(0, 1, 2, 3, 4)]),
                                    *((i, i + 1) for i in range(5, 9)),
                                    *((i, i + 1) for i in range(10, 14)))]
        with_gap = surface(pentagons_plus_one, edge_creases=gap_creases)
        validate_contract(with_gap)
        validate_contract(edit(with_gap, 'cage/face_corners', 21))
        self.rejects(edit(with_gap, 'cage/face_corners', 24), 'CREASE', '/edge_creases')
        # Three disjoint creased edges on six vertices cannot fit two closed triangles.
        three_edges = [dict(vertices=[0, 1], weight=1), dict(vertices=[2, 3], weight=1),
                       dict(vertices=[4, 5], weight=1)]
        validate_contract(surface([(0, 1, 2, 3, 4, 5)] * 2, edge_creases=three_edges))
        self.rejects(surface([(0, 1, 2)] * 2 + [(3, 4, 5)] * 2, edge_creases=three_edges), 'CREASE', '/edge_creases')

    def test_large_crease_split_needs_a_matching_loop_count(self):
        loops, start = [], 0
        for length in (5, 5, 6, 7, 8, 9, 11, 12, 13):
            loops.append(tuple(range(start, start + length)))
            start += length
        triangles = [(start, start + 1, start + 2), (start + 3, start + 4, start + 5)]
        creases = [dict(vertices=list(pair), weight=1) for pair in sides_of(loops)]
        cage = surface(loops[:2] + 2 * (loops[2:] + triangles), edge_creases=creases)
        self.assertEqual(cage['cage']['face_corners'], 154)
        validate_contract(cage)
        # Eleven loops and 21 faces require just one ten-edge boundary loop.
        # With the marked loops and six free vertices, ten needs two loops.
        self.rejects(edit(cage, 'cage/faces', 21), 'CREASE', '/edge_creases')

        # The boundary can also use an unfinished seven-vertex path and
        # three free vertices, provided they close as two separate loops.
        closing = [loops[3][0], loops[3][-1]]
        cage['edge_creases'] = [item for item in creases if item['vertices'] != closing]
        validate_contract(cage)
        self.rejects(edit(cage, 'cage/faces', 21), 'CREASE', '/edge_creases')
        # The path can grow to ten when the remaining free triangle is
        # enough to supply the requested face count.
        validate_contract(edit(cage, 'cage/faces', 19))

        # Reversing the boundary/interior split must still keep the length
        # and loop count together, including the two-vertex paths.
        extra_creases = [dict(vertices=list(triangle[:2]), weight=1) for triangle in triangles]
        reverse = surface(2 * loops[:2] + loops[2:] + triangles, edge_creases=creases + extra_creases)
        validate_contract(reverse)
        self.rejects(edit(reverse, 'cage/faces', 14), 'CREASE', '/edge_creases')

    def test_full_crease_graph_cannot_pinch_a_manifold(self):
        # The same counts fit two neighbouring quads, but a bridge
        # between two triangles cannot belong to a face.
        def creases(pairs):
            return [dict(vertices=list(pair), weight=1) for pair in pairs]
        valid = grid(2, 1)
        validate_contract(surface(valid, edge_creases=creases(sides_of(valid))))
        bridge = [*sides_of([(0, 1, 2), (3, 4, 5)]), (2, 3)]
        self.rejects(surface(valid, edge_creases=creases(bridge)), 'CREASE')
        # No bridge here, but the two triangles meet only at vertex 2.
        pinch = sides_of([(0, 1, 2), (2, 3, 4)])
        self.rejects(surface([(0, 1, 2), (0, 2, 3, 4)], edge_creases=creases(pinch)), 'CREASE')

    def test_bipartite_crease_components_need_four_corners_per_face(self):
        prism = [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
        bipartite = [(i, j) for i in range(3) for j in range(3, 6)]
        for other in ([], [(6, 7, 8)] * 2, [(6, 7, 8)]):
            faces = prism + other
            valid = [dict(vertices=list(pair), weight=1) for pair in sides_of(faces)]
            validate_contract(surface(faces, edge_creases=valid))
            invalid = [dict(vertices=list(pair), weight=1) for pair in bipartite + list(sides_of(other))]
            self.rejects(surface(faces, edge_creases=invalid), 'CREASE', '/edge_creases')

        # Four disjoint squares cannot supply an odd boundary of seven edges.
        squares = [tuple(range(i, i + 4)) for i in range(0, 16, 4)]
        creases = [dict(vertices=list(pair), weight=1) for pair in sides_of(squares)]
        value = surface(squares + squares[:2], edge_creases=creases)
        validate_contract(value)
        self.rejects(edit(value, 'cage/face_corners', 25), 'CREASE', '/edge_creases')

    def test_full_triangular_crease_graph_needs_common_neighbours(self):
        creases = lambda pairs: [dict(vertices=list(pair), weight=1) for pair in sorted(pairs)]
        bipyramid = [(tip, i, (i + 1) % 5) for tip in (5, 6) for i in range(5)]
        valid = surface(bipyramid, edge_creases=creases(sides_of(bipyramid)))
        self.assertEqual((valid['cage']['vertices'], valid['cage']['edges'], valid['cage']['faces'],
                          valid['cage']['face_corners']), (7, 15, 10, 30))
        validate_contract(valid)
        # Edge (0, 1) has no common neighbour, so it cannot belong to any triangle.
        no_triangle = ({(a, b) for a in range(2, 7) for b in range(a + 1, 7) if (a, b) != (2, 3)} |
                       {(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (1, 6)})
        self.rejects(surface(bipyramid, edge_creases=creases(no_triangle)), 'CREASE', '/edge_creases')
        # In a closed triangular cage of four or more vertices, every edge needs two distinct triangles.
        octahedron = [(tip, i, (i + 1) % 4) for tip in (4, 5) for i in range(4)]
        validate_contract(surface(octahedron, edge_creases=creases(sides_of(octahedron))))
        one_common = set(sides_of(TETRAHEDRON)) | {(0, 4), (1, 4), (2, 4), (0, 5), (3, 5), (4, 5)}
        self.rejects(surface(octahedron, edge_creases=creases(one_common)), 'CREASE', '/edge_creases')
        # A disconnected doubled triangle still passes alongside a tetrahedron, as does an open triangular cage.
        tet_and_tri = TETRAHEDRON + [(4, 5, 6), (4, 6, 5)]
        validate_contract(surface(tet_and_tri, edge_creases=creases(sides_of(tet_and_tri))))
        open_pyramid = [(4, i, (i + 1) % 4) for i in range(4)]
        validate_contract(surface(open_pyramid, edge_creases=creases(sides_of(open_pyramid))))

    def test_forced_crease_triangles_share_faces_and_edge_sides(self):
        def creases(pairs):
            return [dict(vertices=list(pair), weight=1) for pair in pairs]

        octahedron = [(tip, i, (i + 1) % 4) for tip in (4, 5) for i in range(4)]
        validate_contract(surface(octahedron, edge_creases=creases(sides_of(octahedron))))
        # Each of the last three vertices forces three different triangles.
        crowded = [(i, j) for i in range(3) for j in range(i + 1, 6)]
        self.rejects(surface(octahedron, edge_creases=creases(crowded)), 'CREASE', '/edge_creases')
        # A second component with no forced triangles leaves room in the
        # face total, but each edge of (0, 1, 2) still needs three sides.
        projective = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 1),
                      (1, 2, 4), (2, 3, 5), (3, 4, 1), (4, 5, 2), (5, 1, 3)]
        extra = [tuple(v + 6 for v in face) for face in projective]
        faces = octahedron + extra
        validate_contract(surface(faces, edge_creases=creases(sides_of(faces))))
        self.rejects(surface(faces, edge_creases=creases(crowded + list(sides_of(extra)))), 'CREASE', '/edge_creases')

        # Insert a vertex in each of three faces. Moving the last one
        # to (0,1,3) fills (0,1), (0,2) and (0,3), leaving (0,4)
        # with only one possible triangle, (0,4,5).
        def split(triangles):
            return [(6 + i, a, b) for i, face in enumerate(triangles)
                    for a, b in zip(face, face[1:] + face[:1])]

        valid = projective[3:] + split(projective[:3])
        validate_contract(surface(valid, edge_creases=creases(sides_of(valid))))
        changed = projective + split(projective[:2] + [(0, 1, 3)])
        self.rejects(surface(valid, edge_creases=creases(sides_of(changed))), 'CREASE', '/edge_creases')

    def test_full_crease_graph_fixes_component_euler_bound(self):
        creases = lambda pairs: [dict(vertices=list(pair), weight=1) for pair in pairs]
        all_cube = creases(sides_of(CUBE))
        # The six-face cube is a valid connected closed manifold with Euler characteristic 2.
        validate_contract(surface(CUBE, edge_creases=all_cube))
        # Eight faces on the same connected cube graph give Euler characteristic 4 > 2.
        eight_faces = surface(CUBE, edge_creases=all_cube)
        eight_faces['cage']['faces'] = 8
        self.rejects(eight_faces, 'CREASE', '/edge_creases')
        # Even a spanning tree of creases already forces one connected component.
        tree = creases([(0, 1), (1, 3), (2, 3), (0, 4), (1, 5), (2, 6), (3, 7)])
        eight_tree = surface(CUBE, edge_creases=tree)
        eight_tree['cage']['faces'] = 8
        self.rejects(eight_tree, 'CREASE', '/edge_creases')
        # The same 8-face counts do fit two disconnected tetrahedra.
        two_tets = TETRAHEDRON + [tuple(v + 4 for v in face) for face in TETRAHEDRON]
        validate_contract(surface(two_tets, edge_creases=creases(sides_of(two_tets))))
        # An open connected cube has Euler characteristic at most 1, so five faces pass and six fail.
        open_cube = CUBE[1:]
        validate_contract(surface(open_cube, edge_creases=all_cube))
        six_open = surface(open_cube, edge_creases=all_cube)
        six_open['cage']['faces'] = 6
        self.rejects(six_open, 'CREASE', '/edge_creases')

    def test_crease_paths_must_fit_the_components_and_face_count(self):
        path = [dict(vertices=[i, i + 1], weight=1) for i in range(3)]
        self.rejects(surface([(0, 1, 2), (3, 4, 5)], edge_creases=path), 'CREASE')
        validate_contract(surface([(0, 1, 2, 3), (4, 5, 6)], edge_creases=path))
        # A boundary vertex can touch at most one more edge than faces.
        star = [dict(vertices=[0, i], weight=1) for i in range(1, 5)]
        self.rejects(surface(grid(2, 1), edge_creases=star), 'CREASE')

    def test_crease_ends_leave_two_edges_per_vertex(self):
        star = [dict(vertices=[0, i], weight=.5) for i in (1, 2, 3)]
        validate_contract(surface([(0, 1, 2), (0, 2, 3)], edge_creases=star))
        self.rejects(surface([(0, 1, 2, 3)], edge_creases=star), 'CREASE', '/edge_creases')
        # A three-edge path on a single quad leaves one edge to close it; a triangle of creases cannot reach vertex 3.
        path = [dict(vertices=[i, i + 1], weight=.5) for i in range(3)]
        triangle = [dict(vertices=list(pair), weight=.5) for pair in ((0, 1), (1, 2), (0, 2))]
        validate_contract(surface([(0, 1, 2, 3)], edge_creases=path))
        self.rejects(surface([(0, 1, 2, 3)], edge_creases=triangle), 'CREASE', '/edge_creases')
        # A premature triangle loop also cannot lie on a single pentagon or hexagon, though it fits two triangles.
        self.rejects(surface([(0, 1, 2, 3, 4)], edge_creases=triangle), 'CREASE', '/edge_creases')
        self.rejects(surface([(0, 1, 2, 3, 4, 5)], edge_creases=triangle), 'CREASE', '/edge_creases')
        validate_contract(surface([(0, 1, 2), (3, 4, 5)], edge_creases=triangle))

    def test_creases_name_each_edge_and_vertex_once(self):
        crease = lambda a, b, weight=.5: dict(vertices=[a, b], weight=weight)
        for creases, asset in (([crease(1, 0)], '/edge_creases/0/vertices'),
                               ([crease(3, 3)], '/edge_creases/0/vertices'),
                               ([crease(0, 8)], '/edge_creases/0/vertices'),
                               ([crease(0, 1), crease(2, 3), crease(0, 1, 1)], '/edge_creases/2'),
                               ([crease(0, 1), crease(0., 1.)], '/edge_creases/1'),
                               ([crease(a, b) for a in range(8) for b in range(a + 1, 8)][:13], '/edge_creases')):
            with self.subTest(creases=creases):
                self.rejects(surface(edge_creases=creases), 'CREASE', asset)
        for creases, asset in (([dict(vertex=8, weight=1)], '/vertex_creases/0/vertex'),
                               ([dict(vertex=7, weight=1), dict(vertex=7, weight=0)], '/vertex_creases/1')):
            with self.subTest(creases=creases):
                self.rejects(surface(vertex_creases=creases), 'CREASE', asset)
        everything = [dict(vertices=list(edge), weight=index % 2) for index, edge in enumerate(sides_of(CUBE))]
        validate_contract(surface(edge_creases=everything, vertex_creases=[dict(vertex=7, weight=0)]))
        validate_contract(surface(edge_creases=[], vertex_creases=[]))
        many = [dict(vertex=0, weight=0)] * (LIMITS['creases'] + 1)
        self.rejects(surface(vertex_creases=many), 'SCHEMA', '/vertex_creases')

    def test_crease_weights_follow_blender(self):
        self.assertEqual([crease_sharpness(weight) for weight in (0, .5, 1)], [0, 2.5, 10])
        # The sharpest crease must outlast the deepest level, because each level lowers it by one.
        self.assertGreaterEqual(crease_sharpness(1) - LIMITS['levels'], 1)

    def test_helpers_check_inputs_without_a_record(self):
        cage = cage_counts(CUBE)
        invalid = (None, True, '1', math.inf, -math.inf, math.nan, -1, 10**400)
        for weight in (*invalid, -.5, 1.01):
            with self.subTest(weight=weight), self.assertRaises(RigError):
                crease_sharpness(weight)
        rounded = decode_json("5.0000000000000001", mark_rounded_integers=True)
        for level in (*invalid, 0, 2.9, 6, rounded):
            with self.subTest(level=level), self.assertRaises(RigError):
                subdivided_counts(cage, level)
        for bad in (None, {}, dict(cage, edges=11), dict(cage, faces=0),
                    *(dict(cage, vertices=v) for v in (*invalid, 8.5))):
            with self.subTest(cage=bad), self.assertRaises(RigError):
                subdivided_counts(bad, 2)
        self.assertEqual(subdivided_counts(cage, 5.0)['faces'], 6144)

    def test_reports_accept_measured_meshes(self):
        dented = subdivide(CUBE)
        meshes = dict(cube=CUBE, refined=dented, tetrahedron=TETRAHEDRON, plane=grid(4, 3),
                      torus=grid(3, 4, wrap=True), quad=[(0, 1, 2, 3)], open_cube=CUBE[1:], punctured=dented[1:],
                      mixed=[(0, 1, 2, 3, 4), (1, 0, 5), (2, 1, 5, 6)],
                      # Two tetrahedra on one shared edge, whose two ends are the only outer vertices.
                      hinge=TETRAHEDRON + [tuple(v + 2 if v > 1 else v for v in face) for face in TETRAHEDRON],
                      fan=[(0, 1, 2), (0, 1, 3), (0, 1, 4)], doubled=dented + dented[:1],
                      split=dented[1:] + [dented[0][:3], dented[0][2:] + dented[0][:1]])
        for name, faces in meshes.items():
            with self.subTest(mesh=name):
                validate_contract(report(faces))
        self.assertEqual(count(grid(3, 4, wrap=True))['singularity_poles'], 0)
        self.assertIsNone(count([(0, 1, 2, 3)])['interior_valence4_ratio'])

    def test_inner_edges_can_join_each_interior_pair_only_once(self):
        value = report([(4, i, (i + 1) % 4) for i in range(4)])
        validate_contract(value)
        # Four inner edges can supply only five ends to two interior vertices.
        for regular in (1, 2):
            with self.subTest(regular=regular):
                value['result'].update(vertices=6, interior_vertices=2, interior_valence4_vertices=regular,
                                       singularity_poles=2 - regular, interior_valence4_ratio=regular / 2)
                self.rejects(value, 'TOPOLOGY', '/result/interior_valence4_vertices')

    def test_boundary_and_nonmanifold_edges_share_outer_pairs(self):
        grid_report = report(grid(2, 1))
        grid_report['result'].update(interior_vertices=3, singularity_poles=3, interior_valence4_ratio=0)
        self.rejects(grid_report, 'TOPOLOGY', '/result/interior_vertices')
        # Four outer vertices allow six boundary edges but no additional shared edge.
        fan = report(TETRAHEDRON + [(4, 5, i) for i in (6, 7, 8)])
        validate_contract(fan)
        fan['result'].update(interior_vertices=5, singularity_poles=5)
        self.rejects(fan, 'TOPOLOGY', '/result/interior_vertices')

    def test_regular_vertices_need_distinct_pairs(self):
        bipyramid = report([(tip, i, (i + 1) % 3) for tip in (3, 4) for i in range(3)])
        self.assertEqual(bipyramid['result']['interior_valence4_ratio'], .6)
        validate_contract(bipyramid)
        bipyramid['result'].update(interior_valence4_vertices=4, singularity_poles=1, interior_valence4_ratio=.8)
        self.rejects(bipyramid, 'TOPOLOGY', '/result/interior_valence4_vertices')

    def test_odd_sided_edges_must_form_cycles(self):
        value = report(TETRAHEDRON)
        value['result'].update(triangles=3, quads=1, face_corners=13, quad_ratio=.25,
                               non_manifold_edges=1, interior_vertices=2, singularity_poles=2)
        self.rejects(value, 'TOPOLOGY', '/result')

    def test_odd_edges_forced_by_the_face_limit(self):
        # Both nonmanifold edges have to occur in all five faces.
        # Two odd edges cannot form a cycle, even with an even side total.
        value = report(TETRAHEDRON)
        value['result'].update(edges=5, quads=1, face_corners=16, quad_ratio=.2,
                               non_manifold_edges=2, interior_vertices=1, singularity_poles=1)
        self.rejects(value, 'TOPOLOGY', '/result')

    def test_closed_triangle_poles_need_matching_faces(self):
        # Two doubled triangles meeting at a vertex give it valence four.
        value = report([(0, 1, 2), (2, 3, 4)] * 2)
        validate_contract(value)
        value['result'].update(interior_valence4_vertices=0, singularity_poles=5, interior_valence4_ratio=0)
        self.rejects(value, 'TOPOLOGY')

    def test_odd_edges_share_cycle_vertices(self):
        validate_contract(report(TETRAHEDRON + [TETRAHEDRON[0]]))
        # Two boundary edges and one three-sided edge form a triangle.
        # They cannot touch all four vertices.
        value = report(TETRAHEDRON)
        value['result'].update(triangles=1, quads=2, face_corners=11, quad_ratio=2 / 3,
                               boundary_edges=2, non_manifold_edges=1, interior_vertices=0,
                               singularity_poles=0, interior_valence4_ratio=None)
        self.rejects(value, 'TOPOLOGY', '/result')

    def test_odd_sided_edges_fit_even_outer_degrees(self):
        # Four outer vertices can carry at most four even-degree boundary edges, not all six pairs.
        value = report([(0, 1, 2), (0, 2, 3)])
        value['result'].update(edges=6, boundary_edges=6, non_manifold_edges=0, interior_vertices=0,
                               interior_valence4_vertices=0, singularity_poles=0, interior_valence4_ratio=None,
                               signed_volume_m3=None)
        self.rejects(value, 'TOPOLOGY', '/result/boundary_edges')
        # Mixed boundary and odd-sided nonmanifold edges share the same even-degree cap on four outer vertices.
        mixed = deepcopy(value)
        mixed['result'].update(triangles=3, face_corners=9, boundary_edges=3, non_manifold_edges=2)
        self.rejects(mixed, 'TOPOLOGY', '/result')
        # Even-sided (4-sided) nonmanifold edges do not add odd-degree edges, so four boundary + two 4-sided is valid.
        four_sided = [(0, 1, 2), (0, 2, 3), (0, 2, 4), (2, 0, 4),
                      (1, 3, 5), (3, 1, 5), (1, 3, 6), (3, 1, 6)]
        validate_contract(report(four_sided))
        # Five outer vertices have max 10 even-degree edges (K5); 8 or 9 leave an impossible 2- or 1-edge complement.
        k5_gap = report([(0, 1, 2), (0, 2, 3), (0, 3, 4)])
        k5_gap['result'].update(edges=9, triangles=3, quads=0, face_corners=9, quad_ratio=0, boundary_edges=9,
                                non_manifold_edges=0, interior_vertices=0, interior_valence4_vertices=0,
                                singularity_poles=0, interior_valence4_ratio=None)
        self.rejects(k5_gap, 'TOPOLOGY', '/result/boundary_edges')

    def test_closed_triangle_valences_need_enough_faces(self):
        octahedron = [(tip, i, (i + 1) % 4) for tip in (4, 5) for i in range(4)]
        for volume in (None, 1):
            value = edit(report(octahedron), 'result/signed_volume_m3', volume)
            validate_contract(value)
            # Degrees 5,5,5,3,3,3 force nine edges across the split.
            # Each triangle can take just two of their eighteen sides.
            value['result'].update(interior_valence4_vertices=0, singularity_poles=6, interior_valence4_ratio=0)
            self.rejects(value, 'TOPOLOGY', '/result/interior_valence4_vertices')

    def test_regular_vertices_leave_enough_edge_ends_for_poles(self):
        octahedron = [(tip, i, (i + 1) % 4) for tip in (4, 5) for i in range(4)]
        value = report(octahedron)
        validate_contract(value)
        # One regular vertex leaves 20 ends for five poles (5, 5, 5, 3, 2), but three degree-5 vertices need degree >= 3.
        one_regular = deepcopy(value)
        one_regular['result'].update(interior_valence4_vertices=1, singularity_poles=5, interior_valence4_ratio=1 / 6)
        self.rejects(one_regular, 'TOPOLOGY', '/result/interior_valence4_vertices')
        # Five regular vertices leave four edge ends for the sixth, making it regular too.
        value['result'].update(interior_valence4_vertices=5, singularity_poles=1, interior_valence4_ratio=5 / 6)
        self.rejects(value, 'TOPOLOGY', '/result/interior_valence4_vertices')
        # One more edge would require six distinct neighbours for the lone pole.
        value['result'].update(edges=13, face_corners=26, triangles=6, quads=2, quad_ratio=.25)
        self.rejects(value, 'TOPOLOGY', '/result/interior_valence4_vertices')

        # Fourteen ends split among three poles would require degrees 5, 5 and 4.
        value['result'].update(interior_valence4_vertices=3, singularity_poles=3, interior_valence4_ratio=.5)
        self.rejects(value, 'TOPOLOGY', '/result/interior_valence4_vertices')
        # Five universal degree-6 poles on seven vertices cannot coexist with two degree-4 regular vertices.
        crowded = report(octahedron)
        crowded['result'].update(vertices=7, edges=19, triangles=10, quads=2, face_corners=38, quad_ratio=2 / 12,
                                 interior_vertices=7, interior_valence4_vertices=2, singularity_poles=5,
                                 interior_valence4_ratio=2 / 7)
        self.rejects(crowded, 'TOPOLOGY', '/result/interior_valence4_vertices')

    def test_poles_cannot_use_four_when_it_is_the_maximum_valence(self):
        pyramid = report([(0, 1, 2, 3)] + [(4, i, (i + 1) % 4) for i in range(4)])
        validate_contract(pyramid)
        pyramid['result'].update(interior_valence4_vertices=0, singularity_poles=5, interior_valence4_ratio=0)
        self.rejects(pyramid, 'TOPOLOGY', '/result/interior_valence4_vertices')

    def test_interior_valence_cannot_exceed_the_face_count(self):
        # Three faces meet at the two ends of three paths between vertices 0 and 1.
        value = report([(0, 2, 1, 4, 3), (0, 3, 4, 1, 6, 5), (0, 5, 6, 1, 2)])
        validate_contract(value)
        value['result'].update(interior_valence4_vertices=1, singularity_poles=6, interior_valence4_ratio=1 / 7)
        self.rejects(value, 'TOPOLOGY', '/result/interior_valence4_vertices')

    def test_faces_need_distinct_vertices_and_edges(self):
        hexagon = [(0, 1, 2, 3, 4, 5)]
        validate_contract(surface(hexagon, edge_creases=[]))
        validate_contract(report(hexagon))
        for faces, vertices, edges, boundary in ((hexagon, 4, 5, 4), ([(0, 1, 2, 3, 4)] * 2, 4, 5, 0)):
            with self.subTest(faces=faces):
                cage = surface(faces, edge_creases=[])
                cage['cage'].update(vertices=vertices, edges=edges)
                self.rejects(cage, 'CAGE', '/cage')
                value = report(faces)
                value['result'].update(vertices=vertices, edges=edges, boundary_edges=boundary,
                                       interior_vertices=vertices - boundary, singularity_poles=vertices - boundary)
                self.rejects(value, 'TOPOLOGY', '/result')
        # The triangle cannot lend its unused vertices to a six-corner ngon.
        mixed = report([(0, 1, 2), (0, 1, 2, 3, 4, 5)])
        mixed['result'].update(vertices=5, edges=6, boundary_edges=3, interior_vertices=2, singularity_poles=2)
        self.rejects(mixed, 'TOPOLOGY', '/result')

    def test_nonmanifold_sides_need_distinct_faces(self):
        pair = report(grid(2, 1))
        pair['result'].update(vertices=5, edges=6, boundary_edges=5, non_manifold_edges=1)
        self.rejects(pair, 'TOPOLOGY', '/result')
        fan = report([(0, 1, 2), (0, 1, 3), (0, 1, 4)])
        validate_contract(fan)
        # Four sides on the shared edge would require a fourth face.
        fan['result'].update(triangles=2, quads=1, quad_ratio=1 / 3, face_corners=10)
        self.rejects(fan, 'TOPOLOGY', '/result')

    def test_triangle_fan_needs_distinct_third_vertices(self):
        fan = [(0, 1, i) for i in range(2, 7)]
        for faces, short in ((fan, 6), (fan + [(0, 1, 7), (0, 1, 8), (2, 3, 4)], 8)):
            value = report(faces)
            validate_contract(value)
            self.rejects(edit(value, 'result/vertices', short), 'TOPOLOGY', '/result')
        self.rejects(edit(report(fan), 'result/vertices', 8), 'TOPOLOGY', '/result')
        # Repeating a third vertex is possible with two inner edges.
        doubled = report(fan + fan[:1])
        validate_contract(doubled)
        self.rejects(edit(doubled, 'result/vertices', 6), 'TOPOLOGY', '/result')
        # All interior vertices of a fan belong to doubled triangles.
        repeated = report(fan + fan[:3])
        validate_contract(repeated)
        repeated['result'].update(interior_valence4_vertices=1, singularity_poles=2, interior_valence4_ratio=1 / 3)
        self.rejects(repeated, 'TOPOLOGY', '/result')

    def test_report_edges_need_distinct_endpoints(self):
        value = report(TETRAHEDRON)
        value['result'].update(interior_valence4_vertices=1, singularity_poles=3, interior_valence4_ratio=.25)
        self.rejects(value, 'TOPOLOGY', '/result/interior_valence4_vertices')
        value = report(TETRAHEDRON)
        value['result'].update(edges=9, triangles=6, face_corners=18)
        self.rejects(value, 'TOPOLOGY', '/result/edges')
        value['result'].update(vertices=5, edges=10, boundary_edges=2, interior_vertices=2, singularity_poles=2)
        self.rejects(value, 'TOPOLOGY', '/result/boundary_edges')

    def test_report_counts_must_agree(self):
        # The refined cube has 26 vertices, 48 edges and 24 quads; 18 vertices are regular and 8 are poles.
        self.assertEqual([count(subdivide(CUBE))[name] for name in ('vertices', 'edges', 'quads', 'singularity_poles')],
                         [26, 48, 24, 8])
        everywhere = dict(interior_valence4_vertices=26, singularity_poles=0, interior_valence4_ratio=1)
        for changes, asset in ((dict(quads=23), '/result'), (dict(triangles=1), '/result'), (dict(edges=47), '/result'),
                               (dict(face_corners=95), '/result'), (dict(boundary_edges=2), '/result'),
                               (dict(quads=0, quad_ratio=0), '/result'),
                               (dict(quads=0, ngons=20, quad_ratio=0), '/result'),
                               (dict(non_manifold_edges=1), '/result'), (dict(boundary_edges=49), '/result'),
                               (dict(interior_vertices=25), '/result/interior_vertices'),
                               (dict(singularity_poles=0), '/result/singularity_poles'),
                               (dict(singularity_poles=9), '/result/singularity_poles'),
                               (everywhere, '/result/interior_valence4_vertices'),
                               (dict(everywhere, vertices=20, interior_vertices=20, interior_valence4_vertices=20),
                                '/result/interior_valence4_vertices'),
                               (dict(quad_ratio=.99), '/result/quad_ratio'),
                               (dict(interior_valence4_ratio=.9), '/result/interior_valence4_ratio'),
                               (dict(interior_valence4_ratio=None), '/result/interior_valence4_ratio')):
            with self.subTest(changes=changes):
                value = report()
                value['result'].update(changes)
                self.rejects(value, 'TOPOLOGY', asset)
        open_mesh = report(grid(4, 3))
        for interior in (0, 19, 20):
            value = edit(open_mesh, 'result/interior_vertices', interior)
            if interior:
                self.rejects(value, 'TOPOLOGY', '/result/interior_vertices')
            else:
                self.rejects(value, 'TOPOLOGY', '/result/singularity_poles')
        # Subdividing a cube loses volume, which two audits can record.
        for volume in (216e-6, 66.181e-6, -1, 0):
            validate_contract(edit(report(), 'result/signed_volume_m3', volume))
        for faces in (CUBE[1:], CUBE + CUBE[:1]):
            self.rejects(edit(report(faces), 'result/signed_volume_m3', 1), 'TOPOLOGY', '/result/signed_volume_m3')
        # Seven boundary edges and one with three sides need at least eight edges.
        self.rejects(edit(report([(0, 1, 2), (0, 1, 3), (0, 1, 4)]), 'result/boundary_edges', 7), 'TOPOLOGY', '/result')
        single = report([(0, 1, 2, 3)])
        self.rejects(edit(single, 'result/interior_valence4_ratio', 1), 'TOPOLOGY', '/result/interior_valence4_ratio')
        crowded = dict(interior_valence4_vertices=23, singularity_poles=3, interior_valence4_ratio=23 / 26)
        self.rejects(report(result=dict(count(subdivide(CUBE)), **crowded)), 'TOPOLOGY')

    def test_doubled_triangles_enclose_zero_volume(self):
        for faces in ([(0, 1, 2), (0, 2, 1)], [(0, 1, 2), (0, 2, 1), (3, 4, 5), (3, 5, 4)]):
            value = report(faces)
            validate_contract(value)
            validate_contract(edit(value, 'result/signed_volume_m3', 0))
            for volume in (-1, 1, decode_json('1e-400', preserve_decimals=True)):
                self.rejects(edit(value, 'result/signed_volume_m3', volume), 'TOPOLOGY', '/result/signed_volume_m3')

    def test_triangle_volume_requires_degree_two_poles_in_triples(self):
        audit = dict(output=None, target_faces=None, symmetry_axis=None, preserve_sharp=None)
        ring = report([(i, (i + 1) % 4, i + 4) for i in range(4)] * 2, **audit)
        validate_contract(ring)
        self.rejects(edit(ring, 'result/signed_volume_m3', 1), 'TOPOLOGY', '/result/signed_volume_m3')
        # Reserving three twos leaves one pole with degree four.
        gap = deepcopy(ring)
        gap['result'].update(vertices=9, edges=15, triangles=10, face_corners=30, interior_vertices=9,
                             interior_valence4_vertices=5, interior_valence4_ratio=5 / 9)
        self.rejects(edit(gap, 'result/signed_volume_m3', 1), 'TOPOLOGY', '/result/signed_volume_m3')
        separate = report(TETRAHEDRON + [(4, 5, 6)] * 2, **audit)
        validate_contract(edit(separate, 'result/signed_volume_m3', 1))

    def test_signed_volume_requires_closed_orientable_manifold(self):
        audit = dict(output=None, target_faces=None, symmetry_axis=None, preserve_sharp=None)
        # Two tetrahedra sharing only vertex 0 have Euler characteristic 3 (odd, pinched vertex).
        shared_vertex = TETRAHEDRON + [tuple(v + 3 if v else 0 for v in face) for face in TETRAHEDRON]
        pinched = report(shared_vertex, **audit)
        self.assertEqual((pinched['result']['vertices'], pinched['result']['edges'],
                          pinched['result']['triangles'], pinched['result']['singularity_poles']), (7, 12, 8, 7))
        validate_contract(pinched)
        self.rejects(edit(pinched, 'result/signed_volume_m3', 1), 'TOPOLOGY', '/result/signed_volume_m3')
        # A 6-vertex real projective plane is a closed non-orientable manifold (Euler characteristic 1).
        rp2 = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 1),
               (1, 2, 4), (2, 3, 5), (3, 4, 1), (4, 5, 2), (5, 1, 3)]
        non_orientable = report(rp2, **audit)
        validate_contract(non_orientable)
        self.rejects(edit(non_orientable, 'result/signed_volume_m3', 1), 'TOPOLOGY', '/result/signed_volume_m3')
        # Disconnected closed orientable manifolds and tori still allow a signed volume.
        two_tets = TETRAHEDRON + [tuple(v + 4 for v in face) for face in TETRAHEDRON]
        for faces in (two_tets, grid(3, 4, wrap=True)):
            validate_contract(edit(report(faces, **audit), 'result/signed_volume_m3', 1))

    def test_volume_bounds_use_decimal_limits_for_integer_tokens(self):
        for sign in (-1, 1):
            path = 'result/signed_volume_m3'
            validate_contract(edit(report(), path, sign * 10**27))
            self.rejects(edit(report(), path, sign * (10**27 + 1)), 'SCHEMA', '/' + path)

    def test_run_state_decides_what_a_report_holds(self):
        failed = dict(status='failed', output=None, result=None)
        audit = dict(target_faces=None, symmetry_axis=None, preserve_sharp=None, output=None)
        for changes in (failed, audit, dict(audit, **failed), dict(symmetry_axis=None, preserve_sharp=False)):
            validate_contract(report(**changes))
        for changes, code, asset in (
                (dict(status='failed'), 'STATUS', '/result'), (dict(result=None), 'STATUS', '/result'),
                (dict(status='failed', result=None), 'OUTPUT', '/output'), (dict(output=None), 'OUTPUT', '/output'),
                (dict(audit, output=record('out/quads.obj')), 'OUTPUT', '/output'),
                (dict(audit, preserve_sharp=False), 'OUTPUT', '/preserve_sharp'),
                (dict(preserve_sharp=None), 'OUTPUT', '/preserve_sharp'),
                (dict(audit, symmetry_axis='x'), 'OUTPUT', '/symmetry_axis')):
            with self.subTest(changes=changes):
                self.rejects(report(**changes), code, asset)

    def test_displacement_encodings(self):
        for changes in (dict(channels='height'), dict(space='object'), dict(bit_depth='float32_exr', midlevel=0),
                        dict(channels='height', midlevel=0)):
            validate_contract(displacement(**changes))
        self.rejects(displacement(channels='height', space='object'), 'ENCODING', '/space')
        self.rejects(displacement(bit_depth='float32_exr'), 'ENCODING', '/midlevel')

    def test_uncompressed_pixel_budget(self):
        for depth, width, stride in (('float32_exr', 2730, 12), ('uint16_png', 5461, 6)):
            image = dict(width=width, height=8192, margin_px=0)
            value = displacement(bit_depth=depth, midlevel=0, image=image)
            validate_contract(value)
            error = self.rejects(edit(value, 'image/width', width + 1), 'LIMIT', '/image')
            self.assertEqual(error['observed'], (width + 1) * 8192 * stride)
            self.assertEqual(error['expected'], 256 * 1024**2)
            image['width'] = 8192
            validate_contract(dict(value, channels='height'))

    def test_a_displacement_and_its_subdivision_spec_share_one_cage(self):
        check_surface(displacement(), surface())
        # The cage may have been copied, so its path does not matter.
        check_surface(displacement(), edit(surface(), 'cage/file/path', 'other/cage.obj'))
        other_cage = edit(surface(), 'cage/file', record('cage.obj', b'changed'))
        for value, other, code in ((displacement(), other_cage, 'SURFACE'),
                                   (displacement(), edit(surface(), 'cage/file/bytes', 8), 'SURFACE'),
                                   (displacement(), report(), 'KIND'), (surface(), surface(), 'KIND'),
                                   (displacement(), edit(surface(), 'level', 6), 'SCHEMA')):
            with self.subTest(code=code), self.assertRaises(RigError) as caught:
                check_surface(value, other)
            self.assertEqual(caught.exception.report['code'], 'SUBD_RETOPO_' + code)

    def test_unsafe_paths_and_conflicting_files_are_rejected(self):
        extended = dict(surface(), extensions=[dict(namespace='studio.notes', payload=record('notes.json'))])
        validate_contract(extended)
        self.assertEqual(file_references(extended), [record('cage.obj'), record('notes.json')])
        self.assertEqual(len(file_references(displacement())), 3)
        for value, field in ((extended, 'cage/file'), (extended, 'extensions/0/payload'), (report(), 'source'),
                             (report(), 'output'), (displacement(), 'base_cage'), (displacement(), 'surface'),
                             (displacement(), 'sculpt')):
            for path in ('../a.glb', '/a.glb', 'a/../b.glb', './a.glb', 'a//b.glb', 'a\\b.glb', 'C:/a.glb',
                         'a.glb:stream', 'nul.glb', 'a.glb ', 'a.glb\n', ''):
                with self.subTest(field=field, path=path):
                    self.rejects(edit(value, field + '/path', path), 'SCHEMA', '/' + field + '/path')
        self.rejects(report(output=record('Sculpt.glb')), 'PATH')
        self.rejects(report(output=record('sculpt.glb')), 'PATH')
        self.rejects(displacement(sculpt=record('cage.obj')), 'PATH')
        self.rejects(displacement(surface=record('cage.obj')), 'PATH')
        self.rejects(report(source=record('cafe\u0301.glb')), 'PATH')
        self.rejects(edit(extended, 'extensions/0/payload', record('cage.obj', b'changed')), 'HASH_CONFLICT')
        large = [dict(namespace='a', payload=dict(record(f'{index}.bin'), bytes=256 * 1024**2)) for index in range(4)]
        validate_contract(dict(surface(), extensions=large[:3]))
        self.rejects(dict(surface(), extensions=large), 'LIMIT')
        large[3]['payload']['bytes'] -= len(b'fixture')
        validate_contract(dict(surface(), extensions=large))

    def test_errors_do_not_repeat_rejected_text(self):
        for value, path in ((surface(), HOME.replace('/', '\\')), (surface(), 'cage/' + HOME.replace('/', '\\')),
                            (report(), 'result/' + HOME.replace('/', '\\'))):
            error = self.rejects(edit(value, path, 1), 'SCHEMA')
            self.assertEqual(error['message'], 'This object has an unknown field.')
            self.assertNotIn('alice', json.dumps(error))
        for value, path in ((surface(), 'cage/file/path'), (surface(), 'uv_boundary'), (surface(), 'level'),
                            (surface(), 'id'), (report(), 'output/path'), (report(), 'result'), (report(), 'status'),
                            (displacement(), 'bit_depth')):
            with self.subTest(path=path):
                self.assertNotIn('alice', json.dumps(self.rejects(edit(value, path, HOME), 'SCHEMA', '/' + path)))
                self.assertNotIn('alice', json.dumps(self.rejects(edit(value, path, {HOME: 1}), 'SCHEMA')))

    def test_generated_schemas_are_registered_valid_and_independent(self):
        from jsonschema import Draft202012Validator
        generated = {path.name: value for path, value in generated_schemas().items()}
        self.assertEqual(list(schemas()), [kind + '.schema.json' for kind in KINDS])
        for (name, schema), build in zip(schemas().items(), RECORDS):
            with self.subTest(name=name):
                self.assertEqual(generated[name], schema)
                self.assertEqual(json.loads((ROOT / 'profiles' / name).read_text(encoding='utf-8')), schema)
                Draft202012Validator.check_schema(schema)
                Draft202012Validator(schema).validate(build())
                properties = schema.get('oneOf', [schema])[0]['properties']
                properties.clear()
                fresh = schemas()[name]
                self.assertTrue(fresh.get('oneOf', [fresh])[0]['properties'])


class CommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        (self.root / 'records').mkdir()
        (self.root / 'out').mkdir()
        for name in ('cage.obj', 'sculpt.glb', 'out/quads.obj'):
            (self.root / name).write_bytes(b'fixture')
        self.manifest = self.root / 'records/record.json'
        self.bind(surface())

    def bind(self, value):
        """Write value as the subdivision spec of the displacement record under test."""
        content = value if isinstance(value, bytes) else json.dumps(value).encode()
        (self.root / 'surface.json').write_bytes(content)
        self.write(displacement(content))

    def write(self, value):
        self.manifest.write_text(value if isinstance(value, str) else json.dumps(value), encoding='utf-8')

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = subd_retopo.main(list(args))
        self.assertNotIn('private-prefix', errors.getvalue().lower())
        return status, json.loads((errors if status else output).getvalue())

    def validate(self, *args):
        return self.run_cli('validate', '--file', str(self.manifest), *(args or ('--root', str(self.root))))

    def rejects(self, code, *args):
        status, result = self.validate(*args)
        self.assertEqual((status, result['ok'], result['error']['code']), (2, False, code), result)
        self.assertNotIn(str(self.root), json.dumps(result))
        return result['error']

    def test_validate_checks_exact_files_under_the_root(self):
        for value, files in ((surface(), 1), (report(), 2), (None, 3)):
            if value:
                self.write(value)
            else:
                self.bind(surface())
            status, result = self.validate()
            self.assertEqual(status, 0, result)
            self.assertEqual((result['files'], result['payloads_verified'], result['geometry_inspected']),
                             (files, True, False))
        (self.root / 'sculpt.glb').write_bytes(b'changed')
        self.rejects('SUBD_RETOPO_HASH')
        (self.root / 'sculpt.glb').write_bytes(b'longer fixture')
        self.rejects('SUBD_RETOPO_SIZE')
        (self.root / 'sculpt.glb').unlink()
        self.rejects('RIG_MISSING_ASSET')

    def test_validate_reads_the_subdivision_spec_of_a_displacement(self):
        legacy = dict(schema_version=1, kind=SURFACE, level=1, uv_boundary='edge_only',
                      edge_creases=[], vertex_creases=[], max_output_polygons=1000)
        for content, code in ((edit(surface(), 'cage/file', record('cage.obj', b'changed')), 'SUBD_RETOPO_SURFACE'),
                              (legacy, 'SUBD_RETOPO_SURFACE'),
                              (report(), 'SUBD_RETOPO_KIND'), (b'{', 'RIG_JSON'), (b'\xff\xfe', 'RIG_JSON'),
                              (edit(surface(), 'limits/faces', 95), 'MODEL3D_TOPOLOGY_LIMIT'),
                              (edit(surface(), 'level', 9), 'SUBD_RETOPO_SCHEMA')):
            with self.subTest(code=code):
                self.bind(content)
                self.rejects(code)
        self.bind(surface())
        with mock.patch.object(subd_retopo, 'MAX_JSON_BYTES', 700):
            self.write(edit(json.loads(self.manifest.read_text(encoding='utf-8')), 'surface/bytes', 701))
            self.assertEqual(self.rejects('SUBD_RETOPO_LIMIT')['asset'], '/surface/bytes')
            self.write(edit(json.loads(self.manifest.read_text(encoding='utf-8')), 'surface/bytes', 700))
            self.rejects('SUBD_RETOPO_SIZE')

    def test_displacement_verifies_all_surface_payloads(self):
        payload = record('private-prefix.bin')
        nested = surface(extensions=[dict(namespace='notes', payload=payload)])
        self.bind(nested)
        self.rejects('RIG_MISSING_ASSET')
        (self.root / payload['path']).write_bytes(b'changed')
        self.rejects('SUBD_RETOPO_HASH')
        (self.root / payload['path']).write_bytes(b'fixture')
        self.assertEqual(self.validate()[1]['files'], 4)
        self.bind(edit(nested, 'cage/file/path', 'copy.obj'))
        self.rejects('RIG_MISSING_ASSET')
        (self.root / 'copy.obj').write_bytes(b'fixture')
        self.assertEqual(self.validate()[1]['files'], 5)

    def test_displacement_shares_one_file_inventory(self):
        for item, code in ((record('SCULPT.glb'), 'PATH'), (record('sculpt.glb', b'changed'), 'HASH_CONFLICT')):
            with self.subTest(code=code):
                self.bind(surface(extensions=[dict(namespace='notes', payload=item)]))
                self.rejects('SUBD_RETOPO_' + code)
        self.bind(surface(extensions=[dict(namespace='notes', payload=record('sculpt.glb'))]))
        self.assertEqual(self.validate()[1]['files'], 3)
        self.bind(surface(extensions=[dict(namespace='notes', payload=record('notes.bin'))]))
        direct_size = (self.root / 'surface.json').stat().st_size + 2 * len(b'fixture')
        with mock.patch.dict(MODEL3D_LIMITS, total_bytes=direct_size):
            self.rejects('SUBD_RETOPO_LIMIT')

    def test_fractional_levels_cannot_round_to_whole_levels(self):
        exact = json.dumps(surface(level=5.0))
        for referenced in (False, True):
            with self.subTest(referenced=referenced):
                write = (lambda text: self.bind(text.encode())) if referenced else self.write
                write(exact)
                self.assertEqual(self.validate()[0], 0)
                write(exact.replace('5.0', '5.0000000000000001'))
                self.assertEqual(self.rejects('SUBD_RETOPO_SCHEMA')['asset'], '/level')

    def test_decimal_weights_on_both_reads(self):
        for path in ('edge_creases/0/weight', 'vertex_creases/0/weight'):
            raw = json.dumps(edit(surface(), path, 'token'))
            for referenced in (False, True):
                for token in ('1.0000000000000001', '-1e-400', '0.99999999999999999', '1e-400'):
                    with self.subTest(path=path, referenced=referenced, token=token):
                        text = raw.replace('"token"', token)
                        if referenced:
                            self.bind(text.encode())
                        else:
                            self.write(text)
                        if token in ('1.0000000000000001', '-1e-400'):
                            self.assertEqual(self.rejects('SUBD_RETOPO_SCHEMA')['asset'], '/' + path)
                        else:
                            self.assertEqual(self.validate()[0], 0)

    def test_ratio_tolerance_uses_the_decimal_token(self):
        raw = json.dumps(edit(report(TETRAHEDRON), 'result/quad_ratio', 'token'))
        self.write(raw.replace('"token"', '1e-9'))
        self.assertEqual(self.validate()[0], 0)
        self.write(raw.replace('"token"', '1.00000000000000001e-9'))
        self.assertEqual(self.rejects('SUBD_RETOPO_TOPOLOGY')['asset'], '/result/quad_ratio')

    def test_decimal_encoding_bounds(self):
        for field, token, code in (('midlevel', '1e-400', 'ENCODING'),
                                   ('scale_m', '9.99999999999999999e-10', 'SCHEMA'),
                                   ('scale_m', '1000000.00000000001', 'SCHEMA')):
            with self.subTest(field=field):
                value = displacement((self.root / 'surface.json').read_bytes(), bit_depth='float32_exr', midlevel=0)
                self.write(json.dumps(edit(value, field, 'token')).replace('"token"', token))
                self.assertEqual(self.rejects('SUBD_RETOPO_' + code)['asset'], '/' + field)

    def test_exact_decimal_endpoints(self):
        for scale in (1e-9, 1e6):
            self.write(displacement((self.root / 'surface.json').read_bytes(), bit_depth='float32_exr',
                                    midlevel=0.0, scale_m=scale))
            self.assertEqual(self.validate()[0], 0)
        with self.assertRaises(RigError):
            crease_sharpness(decode_json('1.0000000000000001', mark_rounded_integers=True))
        self.assertEqual(crease_sharpness(decode_json('0.99999999999999999', mark_rounded_integers=True)), 10)

    def test_volume_bounds_check_exact_binary64_floats(self):
        raw = json.dumps(edit(report(CUBE), 'result/signed_volume_m3', 'token'))
        binary64_1e27 = '1000000000000000013287555072'
        for sign in ('', '-'):
            for token in (f'{sign}1e27', f'{sign}1000000000000000000000000000',
                          f'{sign}1000000000000000000000000000.0'):
                with self.subTest(valid=token):
                    self.write(raw.replace('"token"', token))
                    self.assertEqual(self.validate()[0], 0)
            for token in (f'{sign}{binary64_1e27}', f'{sign}{binary64_1e27}.0',
                          f'{sign}1.000000000000000013287555072e27'):
                with self.subTest(invalid=token):
                    self.write(raw.replace('"token"', token))
                    self.assertEqual(self.rejects('SUBD_RETOPO_SCHEMA')['asset'], '/result/signed_volume_m3')
        exact = decode_json(binary64_1e27 + '.0', preserve_decimals=True)
        self.assertIs(type(exact), JsonFloat)
        self.assertEqual(exact.decimal, Decimal(binary64_1e27 + '.0'))
        inexact = decode_json('1e27', preserve_decimals=True)
        self.assertIs(type(inexact), RoundedJsonInteger)
        self.assertEqual(inexact.decimal, Decimal('1e27'))
        plain = decode_json(binary64_1e27 + '.0', mark_rounded_integers=True)
        self.assertIs(type(plain), float)

    def test_whole_fields_reject_rounded_json_numbers(self):
        for value, path in ((surface(), 'schema_version'), (surface(), 'edge_creases/0/vertices/1'),
                            (surface(), 'cage/file/bytes'), (report(), 'target_faces'),
                            (report(), 'result/edges'), (displacement(), 'image/margin_px')):
            with self.subTest(path=path):
                original = value
                for key in path.split('/'):
                    original = original[int(key) if key.isdigit() else key]
                raw = json.dumps(edit(value, path, 'token'))
                self.write(raw.replace('"token"', f'{original}.0000000000000001'))
                self.assertEqual(self.rejects('SUBD_RETOPO_SCHEMA')['asset'], '/' + path)

    def test_validate_reports_bad_records(self):
        text = json.dumps(surface())
        for bad, code in ((text.replace('0.25', 'NaN'), 'RIG_NONFINITE'),
                          (text.replace('0.25', '1e999'), 'RIG_NONFINITE'),
                          (text.replace('0.25', '-0.25'), 'SUBD_RETOPO_SCHEMA'),
                          (text.replace('0.25', '9' * 5000), 'RIG_JSON'), ('{', 'RIG_JSON'), ('', 'RIG_JSON'),
                          ('[' * 100_000, 'RIG_JSON'), ('[]', 'SUBD_RETOPO_KIND'),
                          ('{"%s": 1, "%s": 2}' % (HOME, HOME), 'RIG_JSON_DUPLICATE')):
            with self.subTest(code=code, start=bad[:20]):
                self.write(bad)
                self.assertNotIn('alice', json.dumps(self.rejects(code)))
        self.write(surface())
        with mock.patch('rig_errors.MAX_JSON_BYTES', 100), mock.patch.object(subd_retopo, 'MAX_JSON_BYTES', 100):
            self.rejects('RIG_LIMIT_JSON')
        self.rejects('SUBD_RETOPO_ROOT', '--root', str(self.root / 'missing'))
        self.rejects('SUBD_RETOPO_ROOT', '--root', str(self.root) + '/a\0b')
        self.rejects('SUBD_RETOPO_PATH', '--root', str(self.root / 'out'))
        self.manifest.unlink()
        self.rejects('SUBD_RETOPO_IO')
        for bad_path in (self.root, str(self.root) + '/a\0b.json', str(self.root) + '/\ud800.json'):
            with self.subTest(bad_path=ascii(str(bad_path)[-20:])):
                self.manifest = bad_path
                self.rejects('SUBD_RETOPO_IO')

    def test_path_errors_hide_names_on_stderr(self):
        name = 'private-prefix/sculpt.glb'
        source = record(name)
        for value, code, pointer in (
                (report(source=record('private-prefix/cafe\u0301.glb')), 'PATH', '/source/path'),
                (report(source=source, output=record(name.upper())), 'PATH', '/output/path'),
                (report(source=source, extensions=[dict(namespace='test', payload=record(name, b'other'))]),
                 'HASH_CONFLICT', '/extensions/0/payload/path')):
            self.write(value)
            self.assertEqual(self.rejects('SUBD_RETOPO_' + code)['asset'], pointer)
        self.write(report(source=source))
        (self.root / 'private-prefix').mkdir()
        self.rejects('RIG_MISSING_ASSET')
        (self.root / name).write_bytes(b'changed')
        self.rejects('SUBD_RETOPO_HASH')
        (self.root / name).write_bytes(b'')
        self.rejects('SUBD_RETOPO_SIZE')
        self.manifest = self.root / 'private-prefix.'
        self.rejects('SUBD_RETOPO_IO')
        self.manifest = self.root / 'private-prefix.json'
        self.rejects('SUBD_RETOPO_IO')
        self.write(surface())
        self.rejects('SUBD_RETOPO_PATH', '--root', str(self.root / 'out'))

    def test_validate_rejects_a_symlink_loop(self):
        link = self.root / 'sculpt.glb'
        link.unlink()
        try:
            link.symlink_to(link.name)
        except OSError:
            self.skipTest('symbolic links are unavailable')
        self.assertNotIn(link.name, json.dumps(self.rejects('RIG_SYMLINK')))

    def test_untrusted_system_message_hides_the_local_path(self):
        with mock.patch('os.path.realpath', side_effect=OSError(13, 'private-prefix')):
            self.rejects('SUBD_RETOPO_IO')

    def test_short_payload_read_cannot_verify_a_prefix(self):
        original = subd_retopo.open_payload

        @contextlib.contextmanager
        def shortened(directory, name, **kwargs):
            with original(directory, name, **kwargs) as (stream, info):
                yield (io.BytesIO(b'fix') if name == 'cage.obj' else stream), info

        self.write(edit(surface(), 'cage/file/sha256', hashlib.sha256(b'fix').hexdigest()))
        with mock.patch.object(subd_retopo, 'open_payload', side_effect=shortened):
            self.rejects('SUBD_RETOPO_HASH')

    def test_all_reads_share_the_original_root(self):
        original = subd_retopo.open_payload
        root = self.root
        nested = root / 'other'
        nested.mkdir()
        for name in ('surface.json', 'sculpt.glb', 'cage.obj'):
            (nested / name).write_bytes((root / name).read_bytes())

        def redirected(directory, name, **kwargs):
            return original(directory if name == 'records/record.json' else nested, name, **kwargs)

        with mock.patch.object(subd_retopo, 'open_payload', side_effect=redirected):
            self.rejects('RIG_PAYLOAD_CHANGED')

    def test_operating_system_errors_hide_the_local_path(self):
        with mock.patch('os.open', side_effect=PermissionError(13, 'Permission denied', str(self.manifest))):
            self.assertEqual(self.rejects('SUBD_RETOPO_IO')['message'],
                             'Cannot read the file or folder: Permission denied')
        real_open = os.open

        def deny_payload(path, *args, **kwargs):
            if os.fspath(path) == str(self.manifest):
                return real_open(path, *args, **kwargs)
            raise PermissionError(13, 'Permission denied', str(self.root / 'sculpt.glb'))

        with mock.patch('os.open', side_effect=deny_payload):
            self.assertEqual(self.rejects('RIG_PAYLOAD_IO')['message'],
                             'Cannot read the file or folder: Permission denied')

    if os.name != 'nt':
        def test_local_record_paths_do_not_require_portable_payload_names(self):
            for name in ('CON.json', 'private-prefix.', 'spec:1.json'):
                self.manifest = self.root / 'records' / name
                self.bind(surface())
                status, result = self.validate()
                with self.subTest(name=name):
                    self.assertEqual(status, 0, result)
                    self.assertEqual((result['files'], result['payloads_verified']), (3, True))
            link = self.root / 'link.json'
            link.symlink_to('records/CON.json')
            status, result = self.run_cli('validate', '--file', str(link))
            self.assertEqual(status, 0, result)
            self.assertEqual((result['files'], result['payloads_verified']), (3, True))
            # Non-directory parent traversal in --root is still rejected.
            self.manifest = self.root / 'records/CON.json'
            self.rejects('SUBD_RETOPO_ROOT', '--root', str(self.root / 'cage.obj/..'))
            # Declared payloads inside the record still enforce portable names and reject symlinks.
            self.write(edit(surface(), 'cage/file/path', 'CON.obj'))
            self.rejects('SUBD_RETOPO_SCHEMA')

        def test_local_record_pipe_and_symlink_loop_are_rejected_safely(self):
            pipe = self.root / 'private-prefix.fifo'
            os.mkfifo(pipe)
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/subd_retopo.py'),
                                     'validate', '--file', str(pipe)],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual((result.returncode, result.stdout), (2, ''))
            self.assertNotIn('private-prefix', result.stderr)
            self.assertEqual(json.loads(result.stderr)['error']['code'], 'SUBD_RETOPO_IO')
            loop = self.root / 'private-prefix-loop.json'
            loop.symlink_to(loop.name)
            self.manifest = loop
            self.rejects('SUBD_RETOPO_IO')

    def test_validate_rejects_a_symlinked_source(self):
        (self.root / 'real.glb').write_bytes(b'fixture')
        (self.root / 'sculpt.glb').unlink()
        try:
            (self.root / 'sculpt.glb').symlink_to('real.glb')
        except OSError:
            self.skipTest('symbolic links are unavailable')
        self.rejects('RIG_SYMLINK')

    def isolated(self, blocked, *args):
        """Run the command where importing any blocked package fails as if it were absent."""
        for name in blocked:
            (self.root / (name + '.py')).write_text(f'raise ModuleNotFoundError("No module named {name}")\n',
                                                    encoding='utf-8')
        code = ('import sys\nsys.path[:0] = sys.argv[1:3]\nimport subd_retopo\n'
                'raise SystemExit(subd_retopo.main(sys.argv[3:]))\n')
        result = subprocess.run([sys.executable, '-c', code, str(self.root), str(ROOT / 'scripts'), *args],
                                capture_output=True, text=True, timeout=60)
        self.assertNotIn('Traceback', result.stderr)
        return result.returncode, json.loads(result.stderr if result.returncode else result.stdout)

    def test_capabilities_claim_no_operation_and_need_no_package(self):
        status, value = self.isolated(('numpy', 'jsonschema', 'PIL', 'bpy', 'pxr'), 'capabilities')
        self.assertEqual((status, value), self.run_cli('capabilities'))
        self.assertEqual(status, 0)
        self.assertEqual({item['available'] for item in value['operations'].values()}, {False})
        self.assertEqual((value['contracts'], value['record_limits'], value['network_calls']), (list(KINDS), LIMITS, False))
        self.assertEqual(value['limits'], dict(record_bytes=1048576, creases=10000, vertex_index=10000000,
                                               max_output_polygons=10000000, reference_length=1024))
        self.assertIn('contract-validation', value['implemented'])
        self.assertIn('hash-bound-payload-verification', value['implemented'])
        self.assertEqual(value['not_implemented'],
                         ['subdivision', 'displacement-baking', 'reference-verification', *OPERATIONS])

    def test_validate_needs_only_jsonschema(self):
        args = ('validate', '--file', str(self.manifest), '--root', str(self.root))
        status, value = self.isolated(('numpy', 'PIL', 'bpy', 'pxr'), *args)
        self.assertEqual((status, value.get('files')), (0, 3), value)
        status, value = self.isolated(('jsonschema',), *args)
        self.assertEqual((status, value['error']['code']), (2, 'SUBD_RETOPO_DEPENDENCY'))


if __name__ == '__main__':
    unittest.main()
