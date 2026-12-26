"""Geometry Nodes contract tests; no Blender run and no compiled geometry is claimed."""
from copy import deepcopy
import contextlib
import io
import json
import os
from pathlib import Path
import random
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from jsonschema import Draft202012Validator
import geonodes
import geonodes_probe_worker as worker
from geonodes_contracts import (CATALOG, KINDS, MAX_LINKS, MAX_NODES, MAX_TRIANGLES, MAX_VERTICES, NODES, SOCKET_TYPES,
                                convertible, graph_sha256, resolve_preset, schemas, socket_state, validate_build,
                                validate_document, validate_graph, validate_preset)
from rig_errors import RigError, decode_json

EXAMPLES = ROOT / 'examples' / 'geonodes'


def example(kind):
    return json.loads((EXAMPLES / f'displaced-grid.{kind}.json').read_text(encoding='utf-8'))


def link(source, output, target, index):
    return {'from': dict(node=source, socket=output), 'to': dict(node=target, socket=index)}


def node(identifier, bl_idname, properties=None, **inputs):
    """Build a node; keyword s2=1.0 sets the literal of input socket 2."""
    return dict(id=identifier, bl_idname=bl_idname, properties=properties or {},
                inputs=[dict(socket=int(key[1:]), value=value) for key, value in inputs.items()])


def graph(nodes, links, **changes):
    return dict(dict(schema_version=1, kind='geonodes-graph', id='test', catalog=CATALOG, seed=0,
                     budgets=dict(max_vertices=1000, max_triangles=1000, max_instances=0), group_inputs=[],
                     group_outputs=[dict(name='Geometry', type='geometry')], nodes=nodes, links=links), **changes)


def receipt(source, **changes):
    file = dict(bytes=10, sha256='0' * 64)
    return dict(dict(schema_version=1, kind='geonodes-build', id='test', catalog=CATALOG,
                     graph_sha256=graph_sha256(source), budgets=source['budgets'], blender_version='4.5.3',
                     counts=dict(vertices=4096, triangles=7938, instances=0),
                     artifacts=dict(blend=dict(file, path='out/grid.blend'), glb=dict(file, path='out/grid.glb'))), **changes)


class GeoNodesTestCase(unittest.TestCase):
    def assertCode(self, code, function, *args, **kwargs):
        with self.assertRaises(RigError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.report['code'], code, caught.exception.report)
        return caught.exception.report


class CatalogTests(GeoNodesTestCase):
    def test_every_catalog_entry_is_consistent(self):
        kinds = {'geometry', 'float', 'int', 'boolean', 'vector', 'rotation', 'color', 'string', 'matrix'}
        for name, entry in NODES.items():
            with self.subTest(node=name):
                self.assertRegex(name, r'^(GeometryNode|FunctionNode|ShaderNode)[A-Za-z]+$')
                for values, default in entry.properties.values():
                    self.assertIn(default, values)
                    self.assertEqual(len(values), len(set(values)))
                for side in (entry.inputs, entry.outputs):
                    self.assertEqual(len(side), len({socket.identifier for socket in side}))
                    for socket in side:
                        if socket.type.startswith('@'):
                            values = entry.properties[socket.type[1:]][0]
                            self.assertLessEqual(set(values), set(SOCKET_TYPES))
                        else:
                            self.assertIn(socket.type, kinds)
                        for option in socket.when:
                            for prop, values in option.items():
                                if prop is not None:
                                    self.assertLessEqual(set(values), set(entry.properties[prop][0]))
                self.assertTrue(any(kind for _, kind, _ in socket_state(name)[1]), 'needs a usable output')

    def test_code_file_scene_and_nested_group_nodes_are_not_listed(self):
        for name in ('ShaderNodeScript', 'ShaderNodeTexImage', 'ShaderNodeTexEnvironment', 'ShaderNodeTexIES',
                     'GeometryNodeGroup', 'ShaderNodeGroup', 'GeometryNodeCustomGroup', 'GeometryNodeImageTexture',
                     'GeometryNodeImportOBJ', 'GeometryNodeImportSTL', 'GeometryNodeImportPLY', 'GeometryNodeImportCSV',
                     'GeometryNodeImportText', 'GeometryNodeImportVDB', 'GeometryNodeObjectInfo',
                     'GeometryNodeCollectionInfo', 'GeometryNodeBake', 'GeometryNodeSimulationInput',
                     'GeometryNodeStringToCurves', 'NodeGroupInput'):
            with self.subTest(node=name):
                self.assertNotIn(name, NODES)
                bad = example('graph')
                bad['nodes'][0]['bl_idname'] = name
                report = self.assertCode('GEONODES_NODE_TYPE', validate_graph, bad)
                self.assertEqual(report['asset'], '/nodes/0/bl_idname')

    def test_properties_select_available_sockets_without_moving_indices(self):
        def available(name, side, **properties):
            return [i for i, (_, kind, _) in enumerate(socket_state(name, properties)[side]) if kind]
        self.assertEqual(available('GeometryNodeDistributePointsOnFaces', 0), [0, 1, 4, 6])
        self.assertEqual(available('GeometryNodeDistributePointsOnFaces', 0, distribute_method='POISSON'), [0, 1, 2, 3, 5, 6])
        self.assertEqual(available('ShaderNodeMath', 0, operation='SINE'), [0])
        self.assertEqual(available('ShaderNodeMath', 0, operation='WRAP'), [0, 1, 2])
        self.assertEqual(available('ShaderNodeVectorMath', 0, operation='REFRACT'), [0, 1, 3])
        self.assertEqual(available('ShaderNodeVectorMath', 1, operation='DOT_PRODUCT'), [1])
        self.assertEqual(available('GeometryNodeMeshLine', 0, mode='END_POINTS', count_mode='RESOLUTION'), [1, 2, 3])
        self.assertEqual(available('GeometryNodeMeshLine', 0, mode='OFFSET', count_mode='RESOLUTION'), [0, 2, 3])
        self.assertEqual(available('ShaderNodeMix', 0, data_type='VECTOR', factor_mode='NON_UNIFORM'), [1, 4, 5])
        self.assertEqual(socket_state('GeometryNodeSwitch', dict(input_type='RGBA'))[1], (('Output', 'color', False),))

    def test_implicit_conversions(self):
        for source, target, expected in (('int', 'vector', True), ('color', 'boolean', True), ('vector', 'rotation', True),
                                         ('rotation', 'vector', True), ('rotation', 'float', False),
                                         ('boolean', 'rotation', False), ('geometry', 'float', False),
                                         ('float', 'geometry', False), ('string', 'int', False), ('string', 'string', True)):
            with self.subTest(source=source, target=target):
                self.assertIs(convertible(source, target), expected)


class ProbeWorkerTests(unittest.TestCase):
    """The comparison logic only; the real sockets are checked inside Blender in CI."""

    class Tree:
        def __init__(self, move=False, default=None):
            self.nodes, self.move, self.default = self, move, default

        def new(self, name):
            move, back = self.move, {value: key for key, value in worker.SOCKETS.items()}

            class Node:
                def _side(self, index):
                    values = {key: getattr(self, key) for key in NODES[name].properties}
                    rows = [SimpleNamespace(identifier=identifier, enabled=kind is not None, is_multi_input=multi,
                                            type=back.get(kind, 'VALUE'))
                            for identifier, kind, multi in socket_state(name, values)[index]]
                    return rows[::-1] if move else rows
                inputs = property(lambda self: self._side(0))
                outputs = property(lambda self: self._side(1))
            item = Node()
            for key, (_, value) in NODES[name].properties.items():
                setattr(item, key, self.default or value)
            return item

        def remove(self, item):
            pass

    def test_matching_moved_and_changed_defaults(self):
        self.assertEqual(worker.check(self.Tree(), 'ShaderNodeClamp'), (2, []))
        count, moved = worker.check(self.Tree(move=True), 'ShaderNodeClamp')
        self.assertEqual((count, [item['side'] for item in moved]), (2, ['inputs', 'inputs']))
        _, changed = worker.check(self.Tree(default='RANGE'), 'ShaderNodeClamp')
        self.assertEqual(changed, [dict(node='ShaderNodeClamp', property='clamp_type', catalog='MINMAX', blender='RANGE')])


class SchemaTests(GeoNodesTestCase):
    def test_generated_profiles_are_current_and_accept_the_examples(self):
        self.assertEqual(set(schemas()), {kind + '.schema.json' for kind in KINDS})
        for name, schema in schemas().items():
            Draft202012Validator.check_schema(schema)
            self.assertEqual((ROOT / 'profiles' / name).read_text(encoding='utf-8'), json.dumps(schema, indent=2) + '\n')
        source = example('graph')
        for value in (source, example('preset'), receipt(source)):
            with self.subTest(kind=value['kind']):
                Draft202012Validator(schemas()[value['kind'] + '.schema.json']).validate(value)
                self.assertEqual(validate_document(value), value)

    def test_versions_and_unknown_fields_are_closed(self):
        for change in (dict(schema_version=2), dict(schema_version=True), dict(catalog='blender-5.0'),
                       dict(script='import os'), dict(seed=-1), dict(seed=1.5), dict(id='bad id'), dict(id='id\n')):
            with self.subTest(change=change):
                self.assertCode('GEONODES_SCHEMA', validate_graph, dict(example('graph'), **change))
        for value in (None, [], 'x', {}, dict(kind=[]), dict(kind='geonodes-other')):
            with self.subTest(value=value):
                self.assertCode('GEONODES_KIND', validate_document, value)

    def test_budgets_stay_inside_the_mesh_export_ceilings(self):
        for name, value in (('max_vertices', MAX_VERTICES + 1), ('max_triangles', MAX_TRIANGLES + 1),
                            ('max_vertices', 0), ('max_instances', -1)):
            bad = example('graph')
            bad['budgets'][name] = value
            with self.subTest(name=name, value=value):
                self.assertCode('GEONODES_SCHEMA', validate_graph, bad)


class GraphTests(GeoNodesTestCase):
    def test_validation_copies_and_normalizes(self):
        source = example('graph')
        before = deepcopy(source)
        source['nodes'][0]['inputs'][0]['value'] = 4
        source['seed'] = 7.0
        result = validate_graph(source)
        self.assertEqual(source['nodes'][0]['inputs'][0]['value'], 4)
        self.assertIsInstance(result['nodes'][0]['inputs'][0]['value'], float)
        self.assertIsInstance(result['seed'], int)
        self.assertEqual(graph_sha256(source), graph_sha256(before))
        self.assertNotEqual(graph_sha256(dict(before, seed=8)), graph_sha256(before))

    def test_node_and_link_limits(self):
        cube = [node('cube', 'GeometryNodeMeshCube'), node('join', 'GeometryNodeJoinGeometry')]
        out = [link('cube', 0, 'join', 0), link('join', 0, 'group_output', 0)]
        fill = [node(f'n{i}', 'GeometryNodeInputIndex') for i in range(MAX_NODES - 2)]
        validate_graph(graph(cube + fill, out))
        self.assertCode('GEONODES_LIMIT', validate_graph, graph(cube + fill + [node('extra', 'GeometryNodeInputID')], out))
        report = self.assertCode('GEONODES_LIMIT', validate_graph, graph(cube, out * (MAX_LINKS // 2) + out[:1]))
        self.assertEqual((report['asset'], report['observed']), ('/links', MAX_LINKS + 1))

    def test_cycles_are_rejected(self):
        loop = [node('a', 'ShaderNodeMath'), node('b', 'ShaderNodeMath'), node('cube', 'GeometryNodeMeshCube')]
        out = link('cube', 0, 'group_output', 0)
        report = self.assertCode('GEONODES_CYCLE', validate_graph, graph(loop, [out, link('a', 0, 'b', 0), link('b', 0, 'a', 0)]))
        self.assertEqual(report['observed'], ['a', 'b'])
        self.assertCode('GEONODES_CYCLE', validate_graph, graph(loop, [out, link('a', 0, 'a', 1)]))
        validate_graph(graph(loop, [out, link('a', 0, 'b', 0), link('a', 0, 'b', 1)]))

    def test_link_errors(self):
        nodes = [node('cube', 'GeometryNodeMeshCube', s1=2), node('move', 'GeometryNodeSetPosition'),
                 node('sine', 'ShaderNodeMath', dict(operation='SINE')), node('join', 'GeometryNodeJoinGeometry')]
        base = [link('cube', 0, 'move', 0), link('move', 0, 'group_output', 0)]
        validate_graph(graph(nodes, base))
        for code, extra in (('SOCKET', link('cube', 2, 'join', 0)),             # output index too high
                            ('SOCKET', link('sine', 0, 'move', 4)),             # input index too high
                            ('SOCKET', link('cube', 1, 'sine', 1)),             # hidden for SINE
                            ('SOCKET', link('group_input', 0, 'sine', 0)),      # no group inputs here
                            ('LINK_TYPE', link('cube', 0, 'sine', 0)),          # geometry to float
                            ('LINK_TYPE', link('sine', 0, 'join', 0)),          # float to geometry
                            ('REFERENCE', link('gone', 0, 'sine', 0)), ('REFERENCE', link('sine', 0, 'gone', 0)),
                            ('REFERENCE', link('group_output', 0, 'join', 0)),  # an output has no outputs
                            ('REFERENCE', link('sine', 0, 'graph_seed', 0)),
                            ('DUPLICATE', link('cube', 0, 'move', 0)), ('DUPLICATE', link('join', 0, 'move', 0)),
                            ('DUPLICATE', link('sine', 0, 'cube', 1))):         # link over a literal
            with self.subTest(code=code, link=extra):
                self.assertCode('GEONODES_' + code, validate_graph, graph(nodes, base + [extra]))
        joined = [link('cube', 0, 'join', 0), link('move', 0, 'join', 0), link('join', 0, 'group_output', 0)]
        validate_graph(graph(nodes, base[:1] + joined))                         # multi-input socket
        self.assertCode('GEONODES_DUPLICATE', validate_graph, graph(nodes, base[:1] + joined + joined[:1]))

    def test_int_literals_span_blenders_whole_range(self):
        for value in (-2**31, 2**31 - 1):
            cube = node('cube', 'GeometryNodeMeshCube', s1=value)
            result = validate_graph(graph([cube], [link('cube', 0, 'group_output', 0)]))
            self.assertEqual(result['nodes'][0]['inputs'][0]['value'], value)

    def test_properties_and_literals(self):
        out = [link('cube', 0, 'group_output', 0)]
        cube = node('cube', 'GeometryNodeMeshCube')
        for code, extra in (('PROPERTY', node('n', 'ShaderNodeMath', dict(operation='EVAL'))),
                            ('PROPERTY', node('n', 'ShaderNodeMath', dict(expression='x'))),
                            ('PROPERTY', node('n', 'ShaderNodeMath', dict(use_clamp='True'))),
                            ('PROPERTY', node('n', 'ShaderNodeMath', dict(operation=True))),
                            ('VALUE', node('n', 'ShaderNodeMath', s0=True)), ('VALUE', node('n', 'ShaderNodeMath', s0='1')),
                            ('VALUE', node('n', 'GeometryNodeMeshCube', s1=2.5)),
                            ('VALUE', node('n', 'GeometryNodeMeshCube', s1=2**31 - 1.5)),
                            ('VALUE', node('n', 'ShaderNodeMath', s0=2 * 10**9)),
                            ('VALUE', node('n', 'GeometryNodeMeshCube', s0=[1, 1, 1, 1])),
                            ('VALUE', node('n', 'GeometryNodeSetPosition', s0=1)),
                            ('VALUE', node('n', 'GeometryNodeStoreNamedAttribute', s2='.hidden')),
                            ('VALUE', node('n', 'GeometryNodeStoreNamedAttribute', s2='a\nb')),
                            ('SOCKET', node('n', 'ShaderNodeMath', dict(operation='SINE'), s1=1)),
                            ('RESERVED', node('group_input', 'ShaderNodeMath')), ('DUPLICATE', node('cube', 'ShaderNodeMath'))):
            with self.subTest(code=code, node=extra):
                self.assertCode('GEONODES_' + code, validate_graph, graph([cube, extra], out))
        twice = node('n', 'ShaderNodeMath')
        twice['inputs'] = [dict(socket=0, value=1), dict(socket=0, value=2)]
        self.assertCode('GEONODES_DUPLICATE', validate_graph, graph([cube, twice], out))
        self.assertCode('RIG_NONFINITE', validate_graph, graph([node('cube', 'GeometryNodeMeshGrid', s0=float('nan'))], out))

    def test_group_interface(self):
        cube, out = [node('cube', 'GeometryNodeMeshCube')], [link('cube', 0, 'group_output', 0)]
        geometry = dict(name='Geometry', type='geometry')
        size = dict(name='Size', type='float', default=1, minimum=0, maximum=2)
        validate_graph(graph(cube, out, group_inputs=[geometry, size]))
        for code, change in (('INTERFACE', dict(group_inputs=[size, geometry])),
                             ('INTERFACE', dict(group_outputs=[dict(name='A', type='float'), geometry])),
                             ('DUPLICATE', dict(group_inputs=[size, size])),
                             ('DUPLICATE', dict(group_outputs=[geometry, geometry])),
                             ('RANGE', dict(group_inputs=[dict(size, default=3)])),
                             ('SCHEMA', dict(group_inputs=[dict(name='Size', type='float')]))):
            with self.subTest(code=code, change=change):
                self.assertCode('GEONODES_' + code, validate_graph, graph(cube, out, **change))
        unlinked = graph(cube + [node('scale', 'ShaderNodeCombineXYZ')], [link('scale', 0, 'cube', 0)])
        self.assertCode('GEONODES_INTERFACE', validate_graph, unlinked)

    def test_malformed_input_never_leaks_an_internal_exception(self):
        rng = random.Random(582)
        junk = [None, True, -1, 10**400, 1e300, 'x', '', [], {}, [[]], {'a': 1}, ['x'] * 3]

        def mutate(value):
            while isinstance(value, (dict, list)) and value:
                key = rng.choice(list(value) if isinstance(value, dict) else range(len(value)))
                if not isinstance(value[key], (dict, list)) or rng.random() < .25:
                    if rng.random() < .3:
                        del value[key]
                    else:
                        value[key] = deepcopy(rng.choice(junk))
                    return
                value = value[key]

        documents = [example('graph'), example('preset'), receipt(example('graph'))]
        rejected = 0
        for _ in range(400):
            bad = deepcopy(rng.choice(documents))
            mutate(bad)
            try:
                validate_document(bad)
            except RigError:
                rejected += 1
        self.assertGreater(rejected, 300)


class PresetTests(GeoNodesTestCase):
    def test_resolve_binds_sliders_and_seed(self):
        preset = example('preset')
        self.assertEqual(resolve_preset(preset), example('graph'))
        result = resolve_preset(preset, dict(height=2, drift=[1, 2, 3], pattern='HETERO_TERRAIN'), seed=99)
        self.assertEqual(result['seed'], 99)
        defaults = {item['name']: item.get('default') for item in result['group_inputs']}
        self.assertEqual((defaults['Height'], defaults['Drift'], defaults['Resolution']), (2.0, [1.0, 2.0, 3.0], 64))
        noise = next(item for item in result['nodes'] if item['id'] == 'noise')
        self.assertEqual(noise['properties']['noise_type'], 'HETERO_TERRAIN')
        self.assertEqual(preset, example('preset'))
        self.assertEqual(validate_graph(result), result)

    def test_resolve_rejects_bad_values(self):
        preset = example('preset')
        for code, values in (('REFERENCE', dict(unknown=1)), ('RANGE', dict(height=2.5)), ('RANGE', dict(drift=[0, 0, 6])),
                             ('RANGE', dict(pattern='MULTIFRACTAL')), ('RANGE', dict(pattern=[])), ('VALUE', dict(height='1')),
                             ('VALUE', dict(height=10**400)), ('VALUE', dict(resolution=9.5)), ('VALUE', dict(drift=[1])),
                             ('VALUE', [])):
            with self.subTest(values=str(values)[:60]):
                self.assertCode('GEONODES_' + code, resolve_preset, preset, values)
        for seed in (-1, 2**31, True, 1.0):
            with self.subTest(seed=seed):
                self.assertCode('GEONODES_VALUE', resolve_preset, preset, seed=seed)

    def test_bindings_ranges_and_options(self):
        def change(index, **fields):
            preset = example('preset')
            preset['parameters'][index].update(fields)
            return preset
        for code, bad in (('REFERENCE', change(1, bind=dict(group_input='Gone'))),
                          ('DUPLICATE', change(1, bind=dict(group_input='Drift'))),
                          ('REFERENCE', change(3, bind=dict(node='gone', property='noise_type'))),
                          ('PROPERTY', change(3, options=['FBM', 'PERLIN'])),
                          ('PROPERTY', change(3, bind=dict(node='noise', property='gone'))),
                          ('RANGE', change(3, default='MULTIFRACTAL')), ('RANGE', change(1, default=3)),
                          ('RANGE', change(1, maximum=5)),                                  # wider than the group input
                          ('DUPLICATE', change(1, id='resolution')),
                          ('SCHEMA', change(3, options=['FBM', 'FBM']))):
            with self.subTest(code=code, parameters=bad['parameters']):
                self.assertCode('GEONODES_' + code, validate_preset, bad)

    def test_a_slider_needs_a_group_input_of_its_own_type(self):
        preset = example('preset')
        del preset['parameters'][0]
        preset['parameters'][0]['bind'] = dict(group_input='Resolution')        # int input, float slider
        self.assertCode('GEONODES_REFERENCE', validate_preset, preset)

    def test_an_option_that_hides_a_linked_socket_is_rejected(self):
        preset = example('preset')
        preset['parameters'][3] = dict(id='space', label='Space', type='enum', default='3D', options=['3D', '1D'],
                                       bind=dict(node='noise', property='noise_dimensions'))
        self.assertCode('GEONODES_SOCKET', validate_preset, preset)
        preset['parameters'][3]['options'] = ['3D', '2D']
        validate_preset(preset)


class BuildTests(GeoNodesTestCase):
    def test_receipt_binds_graph_budget_and_files(self):
        source = example('graph')
        good = receipt(source)
        self.assertEqual(validate_build(good, source), good)
        self.assertCode('GEONODES_BINDING', validate_build, good, dict(source, seed=8))
        budgets = dict(source['budgets'], max_vertices=70000)
        self.assertCode('GEONODES_BINDING', validate_build, dict(good, budgets=budgets), source)
        self.assertCode('GEONODES_BUDGET', validate_build, dict(good, counts=dict(good['counts'], vertices=65537)))
        self.assertCode('GEONODES_BUDGET', validate_build, dict(good, counts=dict(good['counts'], instances=1)))
        for path, code in (('../grid.glb', 'RIG_PATH'), ('/tmp/grid.glb', 'RIG_PATH'), ('grid.obj', 'GEONODES_SCHEMA')):
            bad = deepcopy(good)
            bad['artifacts']['glb']['path'] = path
            with self.subTest(path=path):
                self.assertCode(code, validate_build, bad)
        self.assertCode('GEONODES_SCHEMA', validate_build, dict(good, blender_version='5.0.0'))


class CommandTests(GeoNodesTestCase):
    def run_cli(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = geonodes.main(list(arguments))
        return code, json.loads(output.getvalue() or errors.getvalue())

    def fake_blender(self, body):
        """Install an executable that stands in for Blender's command line only."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / 'blender'
        path.write_text('#!/bin/sh\n' + body + '\n', encoding='utf-8')
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        patch = mock.patch.dict(os.environ, HATCH_BLENDER=str(path))
        patch.start()
        self.addCleanup(patch.stop)

    def test_capabilities_without_blender_or_optional_packages(self):
        # -S hides site-packages, so neither NumPy nor jsonschema can be imported.
        environment = {key: value for key, value in os.environ.items() if key not in ('HATCH_BLENDER', 'PYTHONPATH')}
        environment['PATH'] = ''
        result = subprocess.run([sys.executable, '-S', str(ROOT / 'scripts' / 'geonodes.py'), 'capabilities'],
                                capture_output=True, text=True, env=environment, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report['blender']['available'])
        self.assertFalse(report['jsonschema'])
        self.assertEqual(report['node_types'], sorted(NODES))

    @unittest.skipIf(os.name == 'nt', 'the stand-in executable is a POSIX shell script')
    def test_capabilities_reports_the_installed_version(self):
        self.fake_blender('echo "Blender 4.5.3 LTS"')
        code, report = self.run_cli('capabilities')
        self.assertEqual((code, report['blender']), (0, dict(available=True, version='4.5.3', reason=None, catalog_supported=True)))
        self.fake_blender('echo "Blender 5.0.1"')
        code, report = self.run_cli('capabilities')
        self.assertEqual((code, report['blender']['available'], report['blender']['catalog_supported']), (0, True, False))

    @unittest.skipIf(os.name == 'nt', 'the stand-in executable is a POSIX shell script')
    def test_a_broken_blender_is_reported_not_raised(self):
        for body in ('exit 3', 'echo hello', 'echo "Blender 4.5.3"; exit 1'):
            with self.subTest(body=body):
                self.fake_blender(body)
                code, report = self.run_cli('capabilities')
                self.assertEqual((code, report['blender']['available']), (0, False))
                self.assertTrue(report['blender']['reason'])
        with mock.patch.object(geonodes.subprocess, 'run', side_effect=subprocess.TimeoutExpired('blender', 1)):
            self.assertFalse(geonodes.probe_blender()['available'])

    def test_catalog_verification_needs_a_matching_blender(self):
        with mock.patch.object(geonodes, 'probe_blender', return_value=dict(available=False, catalog_supported=False)):
            code, report = self.run_cli('capabilities', '--verify-catalog')
        self.assertEqual((code, report['error']['code']), (2, 'GEONODES_BLENDER'))
        with mock.patch.object(geonodes, 'probe_blender', return_value=dict(available=True, catalog_supported=True)), \
                mock.patch.object(geonodes, 'verify_catalog', return_value=dict(ok=False)):
            self.assertEqual(self.run_cli('capabilities', '--verify-catalog')[0], 1)

    def test_validate_reports_success_and_structured_failure(self):
        for kind in ('graph', 'preset'):
            code, report = self.run_cli('validate', '--file', str(EXAMPLES / f'displaced-grid.{kind}.json'))
            self.assertEqual((code, report['ok'], report['compiled'], report['nodes']), (0, True, False, 11))
            self.assertEqual(report['graph_sha256'], graph_sha256(example('graph')))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'graph.json'
            for payload, expected in ((b'{"kind":1,"kind":2}', 'RIG_JSON_DUPLICATE'), (b'\xff', 'RIG_JSON'),
                                      (b'[]', 'GEONODES_KIND'), (b' ' * (geonodes.MAX_DOCUMENT_BYTES + 1), 'RIG_LIMIT_JSON')):
                path.write_bytes(payload)
                with self.subTest(expected=expected):
                    code, report = self.run_cli('validate', '--file', str(path))
                    self.assertEqual((code, report['ok'], report['error']['code']), (2, False, expected))
            code, report = self.run_cli('validate', '--file', str(Path(folder) / 'gone.json'))
            self.assertEqual((code, report['error']['code']), (2, 'GEONODES_IO'))


if __name__ == '__main__':
    unittest.main()
