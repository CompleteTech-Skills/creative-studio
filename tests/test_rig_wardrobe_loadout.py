"""Visibility selections from explicitly authored body tags."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from rig_errors import RigError
from rig_models import Geometry, Mesh, RigAsset, SkinWeights
from test_rig_wardrobe_contracts import standalone_item, standalone_loadout
from wardrobe_loadout import resolve_visibility


def fixture():
    meshes = [Mesh(name, np.zeros((1, 3)), np.zeros((0, 3), dtype=int))
              for name in ('hair', 'head', 'arm')]
    weights = {m.id: SkinWeights(m.id, [], np.zeros((1, 4)), np.zeros((1, 4)), np.zeros((0, 4, 4)))
               for m in meshes}
    return RigAsset({'id': 'base'}, Geometry(meshes), weights)


class VisibilityTests(unittest.TestCase):
    def setUp(self):
        self.rig = fixture()
        self.helmet = standalone_item('helmet', 'helmet')
        self.helmet['occluded_body_tags'] = ['hair_top']
        self.cape = standalone_item('cape', 'cape')
        self.cape['occluded_body_tags'] = ['hair_top', 'arm']
        self.tags = {'hair': ['hair_top'], 'arm': ['arm'], 'head': []}

    def test_overlap_and_removal(self):
        for equipped, hidden in [((self.helmet, self.cape), {'hair': ['helmet', 'cape'], 'arm': ['cape']}),
                                 ((self.helmet,), {'hair': ['helmet']}),
                                 ((self.cape,), {'hair': ['cape'], 'arm': ['cape']}),
                                 ((), {})]:
            with self.subTest(equipped=equipped):
                result = resolve_visibility(self.rig, standalone_loadout(*equipped), [self.helmet, self.cape], self.tags)
                self.assertEqual(result.hidden_by_slot, hidden)
                expected = [m.id for m in self.rig.geometry.meshes if m.id not in hidden]
                self.assertEqual([m.id for m in result.meshes], expected)
                self.assertEqual(list(result.weights), expected)
                for mesh in result.meshes:
                    self.assertIs(result.weights[mesh.id], self.rig.weights[mesh.id])
        self.assertEqual([m.id for m in self.rig.geometry.meshes], ['hair', 'head', 'arm'])
        self.assertEqual(list(self.rig.weights), ['hair', 'head', 'arm'])
        self.assertEqual(self.rig.manifest, {'id': 'base'})

    def test_only_authored_tags_and_missing_weights(self):
        del self.rig.weights['head']
        result = resolve_visibility(self.rig, standalone_loadout(self.helmet), [self.helmet], {})
        self.assertEqual([m.id for m in result.meshes], ['hair', 'head', 'arm'])
        self.assertEqual(list(result.weights), ['hair', 'arm'])
        self.assertEqual(result.hidden_by_slot, {})

    def test_invalid_pins_and_unknown_mesh(self):
        bad = standalone_loadout(self.helmet)
        bad['equipped'][0]['item_sha256'] = '0' * 64
        with self.assertRaises(RigError) as error:
            resolve_visibility(self.rig, bad, [self.helmet], {'missing': ['hair_top']})
        self.assertEqual(error.exception.report['code'], 'WARDROBE_ITEM_HASH')
        with self.assertRaises(RigError):
            resolve_visibility(self.rig, standalone_loadout(self.helmet), [self.helmet], {'missing': ['hair_top']})
        for tags in ({'hair': 'hair_top'}, {'hair': [None]}, []):
            with self.subTest(tags=tags), self.assertRaises(RigError):
                resolve_visibility(self.rig, standalone_loadout(), [], tags)
