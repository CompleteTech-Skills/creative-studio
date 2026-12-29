"""Offline grid solver contracts using synthetic asset references."""
import random
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from world_wfc import generate_layout, LayoutError


def tile(name, north, east, south, west, walkable=True):
    return {'id': name, 'asset': 'tiles/' + name, 'walkable': walkable,
            'sockets': dict(north=north, east=east, south=south, west=west)}


class WorldWfcTests(unittest.TestCase):
    def test_delivery_loader_imports_without_checkout_on_path(self):
        scripts = Path(__file__).resolve().parents[1] / 'scripts'
        code = """import sys, unittest
sys.path.insert(0, sys.argv[1])
suite = unittest.TestLoader().discover(sys.argv[2], pattern='test_rig_world_wfc.py')
cases = [case for group in suite for case in group]
assert cases and all(not isinstance(case, unittest.loader._FailedTest) for case in cases), cases
"""
        result = subprocess.run([sys.executable, '-I', '-c', code, str(scripts), str(Path(__file__).resolve().parent)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_repeatable_compatible_and_scene_transforms(self):
        tiles = [tile('open', 'door', 'door', 'door', 'door'),
                 tile('east-west', 'wall', 'door', 'wall', 'door')]
        rules = [('door', 'door'), ('wall', 'wall')]
        random.seed(25)
        before = random.getstate()
        result = generate_layout(tiles, rules, 5, 4, seed=42)
        self.assertEqual(before, random.getstate())
        self.assertEqual(result, generate_layout(tiles, rules, 5, 4, seed=42))
        self.assertEqual(len(result), 20)
        by_id = {t['id']: t for t in tiles}
        seen = {0}
        pending = [0]
        while pending:
            i = pending.pop()
            x, z = i % 5, i // 5
            here = by_id[result[i]['tile_id']]['sockets']
            for dx, dz, a, b in ((1, 0, 'east', 'west'), (-1, 0, 'west', 'east'),
                                  (0, 1, 'south', 'north'), (0, -1, 'north', 'south')):
                if 0 <= x + dx < 5 and 0 <= z + dz < 4:
                    j = (z + dz) * 5 + x + dx
                    there = by_id[result[j]['tile_id']]['sockets']
                    if here[a] == there[b] == 'door' and j not in seen:
                        seen.add(j)
                        pending.append(j)
        self.assertEqual(len(seen), len(result))
        for i, item in enumerate(result):
            x, z = i % 5, i // 5
            self.assertEqual(item['asset'], by_id[item['tile_id']]['asset'])
            self.assertEqual(item['transform'], {'translation': [x, 0, z],
                             'rotation': [0, 0, 0, 1], 'scale': [1, 1, 1]})
            for dx, dz, a, b in ((1, 0, 'east', 'west'), (0, 1, 'south', 'north')):
                if x + dx < 5 and z + dz < 4:
                    neighbor = result[(z + dz) * 5 + x + dx]
                    pair = (by_id[item['tile_id']]['sockets'][a], by_id[neighbor['tile_id']]['sockets'][b])
                    self.assertIn(pair, rules)

    def test_connectivity_uses_reciprocal_doors_and_walkable_only(self):
        sealed = [tile('sealed', 'wall', 'wall', 'wall', 'wall')]
        with self.assertRaises(LayoutError):
            generate_layout(sealed, [('wall', 'wall')], 2, 1, seed=1, retries=2)
        self.assertEqual(len(generate_layout(sealed, [('wall', 'wall')], 2, 1, seed=1, ensure_connected=False)), 2)
        mixed = [tile('one-way', 'wall', 'door', 'wall', 'wall')]
        with self.assertRaises(LayoutError):
            generate_layout(mixed, [('door', 'wall'), ('wall', 'wall')], 2, 1, seed=0, retries=1)
        solid = [tile('solid', 'wall', 'wall', 'wall', 'wall', False)]
        self.assertEqual(len(generate_layout(solid, [('wall', 'wall')], 2, 1, seed=1)), 2)

    def test_impossible_and_work_exhaustion_raise_without_partial_result(self):
        tiles = [tile('mismatch', 'wall', 'a', 'wall', 'b')]
        with self.assertRaises(LayoutError):
            generate_layout(tiles, [('wall', 'wall')], 2, 1, seed=0)
        with self.assertRaises(LayoutError):
            generate_layout([tile('open', 'door', 'door', 'door', 'door')],
                            [('door', 'door')], 3, 3, seed=0, max_work=1)

    def test_bounds_and_bad_inputs(self):
        t = [tile('open', 'door', 'door', 'door', 'door')]
        for kwargs in ({'width': 0}, {'width': 1025}, {'retries': 0}, {'max_work': 0},
                       {'width': True}, {'ensure_connected': 1}, {'seed': 1.5}):
            args = dict(tileset=t, socket_rules=[('door', 'door')], width=1, depth=1, seed=0)
            args.update(kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate_layout(**args)
        with self.assertRaises(ValueError):
            generate_layout(t + t, [('door', 'door')], 1, 1, seed=0)
