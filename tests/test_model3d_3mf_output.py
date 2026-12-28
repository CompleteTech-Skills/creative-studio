from collections import ChainMap
import copy
from decimal import Decimal, localcontext
import io
import sys
import unittest
import zipfile
from unittest.mock import patch
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from rig_models import Geometry, Mesh
from model3d_topology import _closed_volume_sign
import opencad_3mf
from opencad_3mf import write_3mf

CORE = '{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}'
REL = '{http://schemas.openxmlformats.org/package/2006/relationships}'
CT = '{http://schemas.openxmlformats.org/package/2006/content-types}'


def diffuse(name='white', color=None):
    pbr = {'metallicFactor': 0, 'roughnessFactor': 0.65}
    if color is not None:
        pbr['baseColorFactor'] = color
    return {'name': name, 'pbrMetallicRoughness': pbr}


def fixture():
    points = np.array([[0., 0., 0.], [2., 0., 0.], [0., 3., 0.], [0., 0., 4.]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return Geometry([Mesh('one', points, faces, 0, name='Red & part'),
                     Mesh('two', points + [5, 1, 2], faces, 1, name='左側')],
                    [diffuse('red', [1, 0, 0, 1]), diffuse('青', [0, 0, 1, 1])])


def nested_tetrahedra(*scales):
    """A negative scale denotes reversed winding, without moving the center."""
    mesh = fixture().meshes[0]
    center = mesh.positions.mean(axis=0)
    mesh.positions = np.vstack([center + abs(s) * (mesh.positions - center) for s in scales])
    mesh.triangles = np.vstack([(mesh.triangles if s > 0 else mesh.triangles[:, ::-1]) + 4*i
                                for i, s in enumerate(scales)])
    return Geometry([mesh], [diffuse()])


def unit_cube():
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                       [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
             [0, 1, 5], [0, 5, 4], [3, 6, 2], [3, 7, 6],
             [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]]
    return points, faces


class Output(unittest.TestCase):
    def test_package_and_geometry(self):
        g = fixture()
        data = write_3mf(g)
        self.assertEqual(data, write_3mf(g))
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            self.assertEqual(set(z.namelist()), {'[Content_Types].xml', '_rels/.rels', '3D/3dmodel.model'})
            rel = ET.fromstring(z.read('_rels/.rels')).find(REL + 'Relationship')
            self.assertEqual(rel.get('Type'), 'http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel')
            self.assertEqual(rel.get('Target'), '/3D/3dmodel.model')
            types = ET.fromstring(z.read('[Content_Types].xml'))
            self.assertIn(('model', 'application/vnd.ms-package.3dmanufacturing-3dmodel+xml'),
                          [(e.get('Extension'), e.get('ContentType')) for e in types.findall(CT + 'Default')])
            model = ET.fromstring(z.read(rel.get('Target').lstrip('/')))
        self.assertEqual(model.get('unit'), 'millimeter')
        self.assertEqual(model.get('{http://www.w3.org/XML/1998/namespace}lang'), 'und')
        resources = model.find(CORE + 'resources')
        bases = resources.find(CORE + 'basematerials')
        self.assertEqual([b.get('name') for b in bases], ['red', '青'])
        self.assertEqual([b.get('displaycolor') for b in bases], ['#FF0000FF', '#0000FFFF'])
        objects = resources.findall(CORE + 'object')
        self.assertEqual([o.get('name') for o in objects], ['Red & part', '左側'])
        self.assertEqual([o.get('id') for o in objects], [i.get('objectid') for i in model.find(CORE + 'build')])
        for index, obj in enumerate(objects):
            self.assertEqual(obj.get('pid'), bases.get('id'))
            self.assertEqual(obj.get('pindex'), str(index))
            mesh = obj.find(CORE + 'mesh')
            vertices = np.array([[float(v.get(a)) for a in ('x', 'y', 'z')] for v in mesh.find(CORE + 'vertices')])
            triangles = np.array([[int(t.get(a)) for a in ('v1', 'v2', 'v3')] for t in mesh.find(CORE + 'triangles')])
            expected = g.meshes[index].positions[:, [0, 2, 1]] * [1000, -1000, 1000]
            np.testing.assert_allclose(vertices, expected)
            np.testing.assert_array_equal(triangles, g.meshes[index].triangles)
            self.assertTrue((triangles < len(vertices)).all())
            v = vertices[triangles[0]]
            np.testing.assert_allclose(np.cross(v[1]-v[0], v[2]-v[0]), [0, 6000000, 0])

    def test_linear_color_and_shared_material(self):
        g = fixture()
        g.materials[0]['pbrMetallicRoughness']['baseColorFactor'] = [0.5, 0.0031308, 0, 1]
        g.meshes[1].material = 0
        with zipfile.ZipFile(io.BytesIO(write_3mf(g))) as z:
            root = ET.fromstring(z.read('3D/3dmodel.model'))
        resources = root.find(CORE + 'resources')
        self.assertEqual(resources.find(CORE + 'basematerials')[0].get('displaycolor'), '#BC0A00FF')
        self.assertEqual([o.get('pindex') for o in resources.findall(CORE + 'object')], ['0', '0'])

    def test_rejects_implicit_and_explicit_pbr_shading(self):
        for material in (
                {},
                {'pbrMetallicRoughness': {}},
                {'pbrMetallicRoughness': {'baseColorFactor': [1, 0, 0, 1]}},
                {'pbrMetallicRoughness': {'metallicFactor': 0}},
                {'pbrMetallicRoughness': {'roughnessFactor': 0.65}},
                {'pbrMetallicRoughness': {'metallicFactor': 1, 'roughnessFactor': 1}},
                {'pbrMetallicRoughness': {'metallicFactor': 0.5, 'roughnessFactor': 0.65}},
                {'pbrMetallicRoughness': {'metallicFactor': 0, 'roughnessFactor': 1}}):
            g = fixture()
            g.meshes = g.meshes[1:]
            g.materials[1] = material
            with self.subTest(material=material):
                with self.assertRaises(RigError) as error:
                    write_3mf(g)
                self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_APPEARANCE')

    def test_diffuse_profile_defaults_to_white(self):
        g = fixture()
        g.materials[0] = diffuse()
        g.materials[1] = {}
        g.meshes[1].material = 0
        with zipfile.ZipFile(io.BytesIO(write_3mf(g))) as z:
            model = ET.fromstring(z.read('3D/3dmodel.model'))
        base, = model.iter(CORE + 'base')
        self.assertEqual(base.get('displaycolor'), '#FFFFFFFF')

    def test_volume_checks_only_scan_component_vertices(self):
        g = fixture()
        g.meshes = g.meshes[:1]
        mesh = g.meshes[0]
        count = 32
        mesh.positions = np.vstack([mesh.positions + [5 * i, 0, 0] for i in range(count)])
        mesh.triangles = np.vstack([mesh.triangles + 4 * i for i in range(count)])
        with patch("opencad_3mf._closed_volume_sign", wraps=_closed_volume_sign) as volume:
            write_3mf(g)
        # Each tetrahedron is checked before and after coordinate conversion.
        rows = [len(call.args[0]) for call in volume.call_args_list]
        self.assertEqual(rows, [4] * (2 * count))

    def test_hollow_solid_preserves_shells(self):
        # Also put the cavity first and include an island with its own void.
        for scales in ((1, -0.5), (-0.5, 0.25, -0.125, 1), (1, 0.75, -0.5, -0.25)):
            g = nested_tetrahedra(*scales)
            with self.subTest(scales=scales), zipfile.ZipFile(io.BytesIO(write_3mf(g))) as z:
                model = ET.fromstring(z.read('3D/3dmodel.model'))
                mesh, = model.iter(CORE + 'mesh')
                vertices = np.array([[float(v.get(a)) for a in 'xyz'] for v in mesh.find(CORE + 'vertices')])
                faces = np.array([[int(t.get(a)) for a in ('v1', 'v2', 'v3')]
                                  for t in mesh.find(CORE + 'triangles')])
                np.testing.assert_array_equal(faces, g.meshes[0].triangles)
                a, b, c = vertices[faces].transpose(1, 0, 2)
                volume6 = np.einsum('ij,ij->i', a, np.cross(b, c))
                np.testing.assert_allclose(volume6.reshape(-1, 4).sum(axis=1), 24e9 * np.array(scales)**3)

    def test_nested_cavity_work_is_bounded(self):
        # Start with the innermost void so every other shell needs a ray test.
        g = nested_tetrahedra(*(i if i % 2 == 0 else -i for i in range(1, 33)))
        with (patch('opencad_3mf._MAX_CAVITY_EXACT_TESTS', 64, create=True),
              patch('opencad_3mf._triangles_touch', wraps=opencad_3mf._triangles_touch) as touch,
              patch('opencad_3mf._ray_crossing', wraps=opencad_3mf._ray_crossing) as ray):
            with self.assertRaises(RigError) as error:
                write_3mf(g)
            self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_LIMIT')
            self.assertGreater(touch.call_count, 0)
            self.assertGreater(ray.call_count, 0)
            self.assertEqual(touch.call_count + ray.call_count, 64)

    def test_cavity_budgets_span_meshes_and_conversion(self):
        g = nested_tetrahedra(2, -1)
        second = copy.deepcopy(g.meshes[0])
        second.id = 'two'
        g.meshes.append(second)
        # Per mesh and pass, the shell query tests a root and two boxes.
        # Four contact queries and one ray each test a root and four boxes,
        # including misses. Only the sloping outer face needs exact tests.
        for name, per_pass in (('_MAX_CAVITY_BOX_TESTS', 3 + 5 * 5),
                               ('_MAX_CAVITY_EXACT_TESTS', 5)):
            with self.subTest(name=name):
                with patch('opencad_3mf.' + name, 4 * per_pass, create=True):
                    write_3mf(g)
                with patch('opencad_3mf.' + name, 4 * per_pass - 1, create=True):
                    with self.assertRaises(RigError) as error:
                        write_3mf(g)
                    self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_LIMIT')

    def test_cavity_contacts_checked_once_per_pair(self):
        g = nested_tetrahedra(4, -3, 2, -1)
        with patch('opencad_3mf._triangles_touch', wraps=opencad_3mf._triangles_touch) as touch:
            write_3mf(g)
        # Five pairs involve a cavity. Each has four candidate face pairs
        # in both coordinate systems, even when both shells are cavities.
        self.assertEqual(touch.call_count, 5 * 4 * 2)

    def test_cavities_under_shared_edges(self):
        # Rays from each first vertex hit the cube's top diagonal in both
        # coordinate systems. Each pair of triangles must count exactly once.
        cube, faces = unit_cube()
        g = nested_tetrahedra(1)
        mesh = g.meshes[0]
        mesh.positions = np.vstack([64 * cube] + [mesh.positions.astype(int) + 6*i + 1 for i in range(10)])
        mesh.triangles = np.vstack([faces] + [mesh.triangles[:, [0, 2, 1]] + 8 + 4*i for i in range(10)])
        write_3mf(g)
        # A second inward shell inside the first cavity would be accepted
        # if the top diagonal contributed two crossings.
        inner = 1.25 + (mesh.positions[8:12] - 1) / 4
        mesh.triangles = np.vstack([mesh.triangles, mesh.triangles[12:16] - 8 + len(mesh.positions)])
        mesh.positions = np.vstack([mesh.positions, inner])
        with self.assertRaises(RigError):
            write_3mf(g)

    def test_cavity_requires_surrounding_material(self):
        for mode in ('outside', 'crossing', 'touching', 'inside void'):
            g = nested_tetrahedra(1, -0.5, -0.25) if mode == 'inside void' else nested_tetrahedra(1, -0.5)
            points = g.meshes[0].positions
            if mode == 'outside':
                # Inside the bounding box, entirely beyond the sloping face.
                points[4:] = points[:4] / 8 + [1, 1.5, 2]
            elif mode == 'crossing':
                points[5, 0] = 1.75
            elif mode == 'touching':
                points[4, 0] = 0
            with self.subTest(mode=mode), self.assertRaises(RigError) as error:
                write_3mf(g)
            self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_SOLID')

    def test_cavity_clearance_after_conversion(self):
        # The base planes are distinct in meters but coincide in millimeters.
        g = nested_tetrahedra(1, -0.5)
        points = g.meshes[0].positions
        points[:3, 2] = 1.5000000000000047
        points[7, 2] = 2
        points[4:7, 2] = 1.500000000000005
        write_3mf(g)
        points[4:7, 2] = 1.5000000000000049
        with self.assertRaises(RigError) as error:
            write_3mf(g)
        self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_SOLID')

    def test_rejects_invalid_solids(self):
        for mode in ('open', 'winding', 'inverted', 'degenerate', 'mixed_components'):
            g = fixture()
            mesh = g.meshes[0]
            if mode == 'open':
                mesh.triangles = mesh.triangles[:-1]
            elif mode == 'winding':
                mesh.triangles[0] = mesh.triangles[0, ::-1]
            elif mode == 'inverted':
                mesh.triangles = mesh.triangles[:, ::-1]
            elif mode == 'degenerate':
                mesh.positions[1] = mesh.positions[0]
            else:
                mesh.positions = np.vstack((mesh.positions, mesh.positions + 10))
                mesh.triangles = np.vstack((mesh.triangles, mesh.triangles[:, ::-1] + 4))
            with self.subTest(mode=mode), self.assertRaises(RigError):
                write_3mf(g)

    def test_rejects_conversion_collapse(self):
        a, b = 1.5000000000000047, 1.5000000000000049
        for points in ([[a, 0, 0], [b, 0, 0], [a, 1, 0], [a, 0, 1]],
                       [[0, 0, a], [1, 0, a], [0, 1, a], [1, 1, b]]):
            g = fixture()
            g.meshes[0].positions = np.array(points)
            with self.subTest(points=points), self.assertRaises(RigError):
                write_3mf(g)

    def test_rejects_shell_reversal_after_conversion(self):
        # Millimeter rounding reverses the tetrahedron's signed volume
        # without flipping any face. Both orientations fit inside the cube.
        cube, faces = unit_cube()
        thin = np.array([[0, 0, 0], [1, 0, 1e-5], [0, 1, 2e-5], [1, 1, 3e-5]])
        tetra = fixture().meshes[0].triangles
        for paired in (False, True):
            g = fixture()
            mesh = g.meshes[1]
            mesh.positions = np.vstack([4 * cube - 2, thin])
            mesh.triangles = np.vstack([faces, tetra + 8])
            if paired:
                # The second shell flips the other way, preserving the cavity count.
                mesh.positions = np.vstack([mesh.positions, thin - [1.5, 0, 0]])
                mesh.triangles = np.vstack([mesh.triangles, tetra[:, ::-1] + 12])
            with self.subTest(paired=paired):
                with self.assertRaises(RigError) as error:
                    write_3mf(g)
                self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_SOLID')

    def test_decimal_volume_survives_serialization(self):
        g = fixture()
        g.meshes[0].positions = np.array([[0., 0., 0.], [1., 0., 0.00001],
                                          [0., 1., 0.00033], [1., 1., 0.00034]])
        with zipfile.ZipFile(io.BytesIO(write_3mf(g))) as z:
            model = ET.fromstring(z.read('3D/3dmodel.model'))
        vertices = model.find('.//' + CORE + 'vertices')
        with localcontext() as context:
            context.prec = 100
            origin, *points = [[Decimal(v.get(axis)) for axis in 'xyz'] for v in vertices]
            a, b, c = [[x - y for x, y in zip(point, origin)] for point in points]
            determinant = (a[0] * (b[1]*c[2] - b[2]*c[1])
                           - a[1] * (b[0]*c[2] - b[2]*c[0])
                           + a[2] * (b[0]*c[1] - b[1]*c[0]))
            self.assertGreater(determinant, 0)

    def test_conversion_ignores_unbudgeted_state(self):
        class Cache:
            def __deepcopy__(self, memo):
                raise AssertionError('copied unused state')

        class CachedDict(dict):
            pass

        for owner in ('geometry', 'mesh', 'attributes', 'material'):
            g = fixture()
            mesh = g.meshes[0]
            mesh.attributes = CachedDict(NORMAL=np.tile([0., 0., 1.], (4, 1)))
            g.materials[0] = CachedDict(g.materials[0])
            with self.subTest(owner=owner):
                target = {'geometry': g, 'mesh': mesh, 'attributes': mesh.attributes,
                          'material': g.materials[0]}[owner]
                target.cache = Cache()
                self.assertEqual(write_3mf(g, limits={'memory_bytes': 65536}), write_3mf(fixture()))

    def test_arrays_checked_before_validation(self):
        for field, invalid in (
                ('positions', [[0.] * 100000] * 4),
                ('triangles', [[0] * 100000] * 4),
                ('positions', np.zeros((4, 4))),
                ('triangles', np.zeros((4, 3), dtype=float)),
                ('positions', np.zeros((4, 3), dtype=object)),
                ('NORMAL', np.zeros((5, 3))),
                ('NORMAL', np.zeros((4, 3), dtype=complex))):
            g = fixture()
            if field == 'NORMAL':
                g.meshes[1].attributes[field] = invalid
            else:
                setattr(g.meshes[1], field, invalid)
            with self.subTest(field=field, dtype=getattr(invalid, 'dtype', None)), patch(
                    'opencad_3mf.validate_geometry', side_effect=AssertionError('unexpected validation')):
                with self.assertRaises(RigError) as error:
                    write_3mf(g, limits={'memory_bytes': 65536})
                self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_GEOMETRY')

    def test_position_precision_before_solid_checks(self):
        if np.dtype(np.longdouble).itemsize <= 8:
            # Some platforms store longdouble as binary64.
            g = fixture()
            g.meshes[0].positions = g.meshes[0].positions.astype(np.longdouble)
            self.assertEqual(write_3mf(g), write_3mf(fixture()))
            return

        # Two opposite fans are closed but coplanar. Exact volume would
        # retain all 102 coordinate ratios together, even for a rejected mesh.
        i = np.arange(1, 35, dtype=np.longdouble)
        exponent = max(-16000, np.finfo(np.longdouble).minexp)
        points = np.ldexp(np.column_stack((i, i*i, i+1)), exponent)
        faces = [[j, (j+1) % 32, 32] for j in range(32)]
        faces += [[(j+1) % 32, j, 33] for j in range(32)]
        g = Geometry([Mesh('a', points, np.array(faces))], [diffuse()])
        with patch('opencad_3mf._solid', side_effect=AssertionError('unexpected solid check')):
            with self.assertRaises(RigError) as error:
                write_3mf(g, limits={'memory_bytes': 200000})
        self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_GEOMETRY')

    def test_source_node_checked_before_copy(self):
        g = fixture()
        g.meshes[1].source_node = 7
        write_3mf(g, limits={'memory_bytes': 65536})
        for value in ([0] * 100000, True, 1.5):
            g.meshes[1].source_node = value
            with self.subTest(kind=type(value)), patch('model3d_coordinates.copy.deepcopy',
                                                       side_effect=AssertionError('unexpected copy')):
                with self.assertRaises(RigError) as error:
                    write_3mf(g, limits={'memory_bytes': 65536})
                self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_GEOMETRY')

    def test_morphs_rejected_before_validation(self):
        for field in ('morphs', 'morph_defaults'):
            g = fixture()
            if field == 'morphs':
                g.meshes[0].morphs['m'] = {'POSITION': np.zeros((4, 3))}
            else:
                g.meshes[0].morph_defaults = {str(i): 0 for i in range(100000)}
            with self.subTest(field=field), patch('opencad_3mf.validate_geometry') as validate:
                with self.assertRaises(RigError):
                    write_3mf(g, limits={'memory_bytes': 65536})
                validate.assert_not_called()

    def test_attributes_checked_before_validation(self):
        g = fixture()
        normals = np.tile([0., 0., 1.], (4, 1))
        g.meshes[0].attributes['NORMAL'] = normals
        write_3mf(g, limits={'memory_bytes': 65536})
        for with_normals in (False, True):
            attributes = {'NORMAL': normals} if with_normals else {}
            attributes['x' * 1_000_000] = normals
            g.meshes[1].attributes = attributes
            with self.subTest(with_normals=with_normals), patch('opencad_3mf.validate_geometry') as validate:
                with self.assertRaises(RigError) as error:
                    write_3mf(g, limits={'memory_bytes': 65536})
                self.assertEqual(validate.call_count, 0)
                self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_APPEARANCE')
                self.assertEqual(str(error.exception), 'Non-normal vertex attributes are unsupported.')

    def test_chain_maps_rejected_before_length_check(self):
        normals = {'NORMAL': np.tile([0., 0., 1.], (4, 1))}
        for field in ('attributes', 'morphs', 'morph_defaults', 'images', 'textures',
                      'samplers', 'extensions_used', 'meshes'):
            g = fixture()
            owner = g.meshes[0] if field in ('attributes', 'morphs', 'morph_defaults') else g
            setattr(owner, field, ChainMap(normals, normals))
            with (self.subTest(field=field),
                  patch.object(ChainMap, '__bool__', side_effect=AssertionError('tested ChainMap truth')),
                  patch.object(ChainMap, '__len__', side_effect=AssertionError('queried ChainMap length'))):
                with self.assertRaises(RigError):
                    write_3mf(g, limits={'memory_bytes': 65536})

    def test_attribute_count_uses_dict_storage(self):
        class CachedDict(dict):
            def __len__(self):
                raise AssertionError('queried custom length')

        g = fixture()
        g.meshes[0].attributes = CachedDict()
        g.meshes[1].attributes = CachedDict(NORMAL=np.tile([0., 0., 1.], (4, 1)))
        self.assertEqual(write_3mf(g, limits={'memory_bytes': 65536}), write_3mf(fixture()))

    def test_name_memory_before_quoting(self):
        # Both quote types force &quot; expansion. The emoji makes the
        # entire escaped string use four bytes per character.
        name = '"' * 4094 + "'😀"
        for field in ('name', 'id', 'material'):
            mesh = fixture().meshes[0]
            mesh.id = 'a'
            g = Geometry([mesh], [diffuse()])
            if field == 'material':
                g.materials[0]['name'] = name
            elif field == 'id':
                mesh.name = ''
                mesh.id = name
            else:
                mesh.name = name
            with self.subTest(field=field):
                with patch('opencad_3mf.quoteattr', side_effect=AssertionError('unexpected quoting')):
                    with self.assertRaises(RigError) as error:
                        write_3mf(g, limits={'memory_bytes': 180000})
                    self.assertEqual(error.exception.report['code'], 'MODEL3D_3MF_LIMIT')
                data = write_3mf(g, limits={'memory_bytes': 512000})
                with zipfile.ZipFile(io.BytesIO(data)) as z:
                    model = ET.fromstring(z.read('3D/3dmodel.model'))
                tag = 'base' if field == 'material' else 'object'
                self.assertEqual(model.find('.//' + CORE + tag).get('name'), name)

    def test_material_memory_before_validation(self):
        g = fixture()
        g.materials.extend({} for _ in range(10000))
        with self.assertRaises(RigError):
            write_3mf(g, limits={'memory_bytes': 65536})
        g = fixture()
        g.materials.append({'name': '&' * 10000})
        with self.assertRaises(RigError):
            write_3mf(g, limits={'memory_bytes': 65536})

    def test_rejections_and_budgets(self):
        for mutate in (lambda g: g.meshes[0].attributes.update(COLOR_0=np.ones((4, 4))),
                       lambda g: g.materials[0].update(alphaMode='BLEND'),
                       lambda g: g.materials[0]['pbrMetallicRoughness'].update(baseColorFactor=[1, 0, 0, 0.5]),
                       lambda g: g.meshes[0].morphs.update(m={'POSITION': np.zeros((4, 3))}),
                       lambda g: setattr(g.meshes[0], 'name', 'bad\x00name'),
                       lambda g: setattr(g.meshes[0], 'name', 'bad\nname')):
            g = fixture(); mutate(g)
            with self.assertRaises(RigError): write_3mf(g)
        for limits in ({'vertices': 7}, {'triangles': 7}, {'parts': 1}, {'file_bytes': 100},
                       {'memory_bytes': 100}, {'file_bytes': True}, {'unknown': 1}):
            with self.subTest(limits=limits), self.assertRaises(RigError): write_3mf(fixture(), limits=limits)
        g = fixture(); original = copy.deepcopy(g)
        write_3mf(g)
        np.testing.assert_array_equal(g.meshes[0].positions, original.meshes[0].positions)

if __name__ == '__main__': unittest.main()
