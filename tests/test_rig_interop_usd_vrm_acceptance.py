"""Offline expression binds against the geometry actually emitted in a GLB."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rig_test_helpers import fixture
from rig_gltf import export_gltf, read_gltf
from rig_skinning import generate_skin_weights
from vrm_expressions import export_expressions


def control(morphs):
    return dict(schema_version=1, morphs=morphs, bones={}, incompatible=[])


class VrmExpressionInteropTests(unittest.TestCase):
    def test_expression_binds_displace_exported_mesh_vertices(self):
        with tempfile.TemporaryDirectory() as directory:
            rig = fixture(directory, animated=False)
            face = rig.geometry.meshes[0]
            face.id = 'face'
            teeth = deepcopy(face)
            teeth.id = 'teeth'
            # Different orders and deltas make a wrong target or owner observable.
            face.morphs = {
                'blink': {'POSITION': np.array([[0, 0, .4], [0, 0, 0], [0, 0, 0], [0, 0, 0]])},
                'smirk': {'POSITION': np.array([[.6, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])},
            }
            teeth.morphs = {
                'smirk': {'POSITION': np.array([[0, .8, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]])},
                'blink': {'POSITION': np.array([[0, 0, -.2], [0, 0, 0], [0, 0, 0], [0, 0, 0]])},
            }
            rig.geometry.meshes.append(teeth)
            rig.weights = generate_skin_weights(rig.geometry, rig.skeleton)
            path = Path(directory) / 'expressions.glb'
            export_gltf(rig, path)
            glb = read_gltf(path)
            doc = glb.json
            owners = {mesh['extras']['hatchMeshId']: i for i, mesh in enumerate(doc['meshes'])}
            self.assertEqual(set(owners), {'face', 'teeth'})
            self.assertEqual(len(owners), len(doc['meshes']))
            for mesh_index in owners.values():
                nodes = [node for node in doc['nodes'] if node.get('mesh') == mesh_index]
                self.assertEqual(len(nodes), 1)
                self.assertIn('skin', nodes[0])
                attrs = doc['meshes'][mesh_index]['primitives'][0]['attributes']
                self.assertIn('JOINTS_0', attrs)
                self.assertIn('WEIGHTS_0', attrs)

            controls = {'blink': control({'blink': .5}),
                        'cheekPuff': control({'face::smirk': .5})}
            expressions = export_expressions(controls, doc, owners)

            def displacements(expression):
                result = {}
                for bind in expression['morphTargetBinds']:
                    node = doc['nodes'][bind['node']]
                    mesh = doc['meshes'][node['mesh']]
                    mesh_id = mesh['extras']['hatchMeshId']
                    primitive = mesh['primitives'][0]
                    base = glb.accessor(primitive['attributes']['POSITION'])
                    delta = glb.accessor(primitive['targets'][bind['index']]['POSITION'])
                    self.assertNotIn(mesh_id, result)
                    result[mesh_id] = (base, base + bind['weight'] * delta)
                return result

            blink = displacements(expressions['preset']['blink'])
            self.assertEqual(set(blink), {'face', 'teeth'})
            for mesh_id, expected in [('face', [0, 0, .2]), ('teeth', [0, 0, -.1])]:
                base, moved = blink[mesh_id]
                np.testing.assert_allclose(moved[0] - base[0], expected, atol=1e-6)
                np.testing.assert_allclose(moved[1], base[1], atol=1e-6)

            custom = displacements(expressions['custom']['cheekPuff'])
            self.assertEqual(set(custom), {'face'})
            base, moved = custom['face']
            np.testing.assert_allclose(moved[0] - base[0], [.3, 0, 0], atol=1e-6)
            np.testing.assert_allclose(moved[1], base[1], atol=1e-6)
            with self.assertRaisesRegex(ValueError, 'Missing morph target'):
                export_expressions({'missing': control({'teeth::absent': 1})}, doc, owners)
