"""CPU evaluation of the bounded typed material graph contract."""
import hashlib
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from lookdev_contracts import Registry, canonical_bytes
from rig_errors import RigError
from lookdev_graph import evaluate_material_graph


def common(kind, identifier):
    return dict(schema_version=1, kind=kind, id=identifier, version='1.0.0', dependencies=[],
                provenance=dict(origin='procedural-fixture', tool='lookdev-graph-test',
                                created_at='2026-10-23T00:00:00Z', source_hashes=[],
                                attribution='Self-authored engineering fixture',
                                license=dict(identifier='CC0-1.0', source='self-authored')),
                validation_status='unvalidated', capabilities=[])


def policy():
    return dict(strict=True, allow_approximations=False,
                required_features=['metallic-roughness'], fallback='reject')


def ref(value, payload):
    return dict(id=value['id'], version=value['version'], kind=value['kind'],
                path=value['id'] + '.json', sha256=hashlib.sha256(payload).hexdigest())


def graph(identifier, nodes):
    output = next(node for node in nodes if node['id'] == 'surface')
    for socket, value in (('base_color', dict(value=[.8, .8, .8], encoding='linear-srgb')),
                          ('roughness', .5), ('metallic', 0.0)):
        if socket not in output['inputs']:
            node_id = 'default-' + socket
            if socket == 'base_color':
                nodes.insert(-1, dict(id=node_id, type='constant-color', inputs={}, value=value))
                link_socket = 'color'
            else:
                nodes.insert(-1, dict(id=node_id, type='constant-float', inputs={}, value=value))
                link_socket = 'value'
            output['inputs'][socket] = dict(node=node_id, socket=link_socket)
    return dict(**common('material-graph3d', identifier), nodes=nodes,
                output=dict(node='surface', socket='surface'), render_policy=policy())


def surface(nodes):
    return dict(id='surface', type='principled-output', inputs=nodes)


def material(graph_ref=None, identifier='mat'):
    result = dict(**common('material3d', identifier), workflow='metallic-roughness',
                  surface=dict(base_color=[0.8, 0.8, 0.8, 1], base_color_space='linear-srgb',
                               metallic=0, roughness=.5, ior=1.5, opacity=1,
                               alpha_mode='OPAQUE', alpha_cutoff=.5, double_sided=False,
                               normal_orientation='opengl-positive-y'),
                  texture_slots={}, variants={}, render_policy=policy())
    if graph_ref:
        result['graph'] = graph_ref
        result['dependencies'] = [graph_ref]
    return result


class LookdevGraphTests(unittest.TestCase):
    def registry(self, nodes, *, inherited=False):
        g = graph('g', nodes)
        gb = canonical_bytes(g)
        gr = ref(g, gb)
        base = material(gr if not inherited else None, 'base')
        entries = [('g.json', gb), ('base.json', canonical_bytes(base))]
        selected = ref(base, entries[-1][1])
        if inherited:
            derived = dict(**common('material-variant3d', 'variant'), base_material=selected,
                           overrides={}, graph=gr, render_policy=policy())
            derived['dependencies'] = [selected, gr]
            entries.append(('variant.json', canonical_bytes(derived)))
            selected = ref(derived, entries[-1][1])
        return Registry(entries), selected, gb

    def test_hand_calculated_mix_and_shared_subgraph(self):
        nodes = [
            dict(id='red', type='constant-color', inputs={}, value=dict(value=[1, 0, 0], encoding='linear-srgb')),
            dict(id='blue', type='constant-color', inputs={}, value=dict(value=[0, 0, 1], encoding='linear-srgb')),
            dict(id='factor', type='constant-float', inputs={}, value=.25),
            dict(id='mix', type='mix-color', inputs=dict(a=dict(node='red', socket='color'),
                 b=dict(node='blue', socket='color'), factor=dict(node='factor', socket='value'))),
            surface(dict(base_color=dict(node='mix', socket='color')))]
        registry, mr, _ = self.registry(nodes)
        result = evaluate_material_graph(registry, mr, [(0.0, 0.0)])
        self.assertEqual(result[0]['base_color'], [.75, 0, .25, 1])

        # A common upstream value feeds multiple surface properties and remains valid.
        nodes = [dict(id='v', type='constant-float', inputs={}, value=.4),
                 surface(dict(roughness=dict(node='v', socket='value'),
                              metallic=dict(node='v', socket='value')))]
        registry, mr, _ = self.registry(nodes)
        value = evaluate_material_graph(registry, mr, [None])[0]
        self.assertEqual((value['roughness'], value['metallic']), (.4, .4))

    def test_uses_inherited_graph_and_preserves_source_bytes(self):
        nodes = [dict(id='c', type='constant-color', inputs={},
                      value=dict(value=[.1, .2, .3], encoding='linear-srgb')),
                 surface(dict(base_color=dict(node='c', socket='color')))]
        registry, mr, original = self.registry(nodes, inherited=True)
        self.assertEqual(evaluate_material_graph(registry, mr, [None])[0]['base_color'], [.1, .2, .3, 1])
        self.assertEqual(registry.get(registry.reference('g', '1.0.0'))['nodes'], nodes)
        self.assertEqual(original, canonical_bytes(registry.get(registry.reference('g', '1.0.0'))))

    def test_work_limit_is_enforced(self):
        registry, mr, _ = self.registry([
            dict(id='a', type='constant-float', inputs={}, value=.5),
            surface(dict(roughness=dict(node='a', socket='value')))])
        with self.assertRaises(RigError):
            evaluate_material_graph(registry, mr, [None], max_work=1)

    def test_multiply_and_clamp_are_evaluated(self):
        nodes = [dict(id='a', type='constant-float', inputs={}, value=2),
                 dict(id='b', type='constant-float', inputs={}, value=.75),
                 dict(id='product', type='multiply-float', inputs=dict(
                     a=dict(node='a', socket='value'), b=dict(node='b', socket='value'))),
                 dict(id='bounded', type='clamp-float', inputs=dict(
                     value=dict(node='product', socket='value'))),
                 surface(dict(roughness=dict(node='bounded', socket='value')))]
        registry, mr, _ = self.registry(nodes)
        self.assertEqual(evaluate_material_graph(registry, mr, [None])[0]['roughness'], 1.0)

    def test_missing_texture_sample_fails_before_result(self):
        tex = dict(**common('texture3d', 'tex'), file=dict(path='tex.bin', sha256=hashlib.sha256(b'x').hexdigest(), bytes=1),
                   role='roughness', encoding='data', width=1, height=1, channels=1,
                   bit_depth=8, wrap='clamp', filter='nearest', normal_orientation='not-applicable')
        tb = canonical_bytes(tex)
        tr = ref(tex, tb)
        nodes = [dict(id='sample', type='texture', inputs={}, texture=tr, channels='r'),
                 surface(dict(roughness=dict(node='sample', socket='value')))]
        g = graph('g', nodes)
        g['dependencies'] = [tr]
        gb = canonical_bytes(g)
        mr = material(ref(g, gb))
        mr['dependencies'] = [ref(g, gb)]
        registry = Registry([('tex.json', tb), ('g.json', gb), ('mat.json', canonical_bytes(mr))],
                            payloads={'tex.bin': b'x'})
        with self.assertRaises(RigError):
            evaluate_material_graph(registry, ref(mr, canonical_bytes(mr)), [(0.2, 0.3)])
        calls = []
        result = evaluate_material_graph(
            registry, ref(mr, canonical_bytes(mr)), [(0.2, 0.3)],
            sampler=lambda texture_ref, location, channels: calls.append(
                (texture_ref['id'], location, channels)) or .3)
        self.assertEqual(calls, [('tex', (0.2, 0.3), 'r')])
        self.assertEqual(result[0]['roughness'], .3)


if __name__ == '__main__':
    unittest.main()
