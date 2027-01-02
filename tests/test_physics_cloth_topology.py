"""World-space cloth surface admission on exact native Scene3D sources."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from physics_backend_example import build_inputs
from physics_backends import BackendError
from physics_cloth_topology import admit_cloth_topology
from scene3d_contracts import load_project


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


class ClothTopologyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.world, self.payloads = build_inputs()
        # Replace the native sphere with a two-triangle open sheet. It has a
        # nonidentity Scene3D transform so edge lengths and pins are world-space.
        points = [(0, 0, 0), (2, 0, 0), (2, 0, 1), (0, 0, 1)]
        self.triangles = [(0, 1, 2), (0, 2, 3)]
        self._replace_ball(points, self.triangles)
        self.world['components'] = [dict(id='ball', category='cloth', geometry='ball-asset',
            material='engineering', parent=None, pins=[0, 3], vertex_count=4,
            stiffness=1, damping=0, mass=1, colliders=[])]
        for name, data in self.payloads.items():
            (self.root / name).write_bytes(data)
        self.bundle = load_project(self.root)

    def _replace_ball(self, points, triangles):
        old = self.payloads['ball.obj']
        data = ('# native cloth source\n' + ''.join('v %s %s %s\n' % p for p in points) +
                ''.join('f %d %d %d\n' % tuple(i + 1 for i in f) for f in triangles)).encode()
        self.payloads['ball.obj'] = data
        digest = hashlib.sha256(data).hexdigest()
        def update(value):
            if isinstance(value, dict):
                for key, child in list(value.items()):
                    if key == 'sha256' and child == hashlib.sha256(old).hexdigest():
                        value[key] = digest
                    elif key == 'bytes' and child == len(old):
                        value[key] = len(data)
                    else:
                        update(child)
            elif isinstance(value, list):
                for child in value: update(child)
        for name, payload in list(self.payloads.items()):
            if name.endswith('.json'):
                document = json.loads(payload)
                update(document)
                if document.get('id') == 'ball-asset':
                    document['resources'].update(vertices=len(points), triangles=len(triangles), bytes=len(data))
                    document['bounds'] = dict(minimum=[min(p[i] for p in points) for i in range(3)],
                                              maximum=[max(p[i] for p in points) for i in range(3)])
                self.payloads[name] = canonical(document)
        scene = next(json.loads(v) for k, v in self.payloads.items() if k.endswith('.json') and json.loads(v).get('kind') == 'scene3d-scene')
        self.world['scene'] = dict(id=scene['id'], version=scene['version'], path='physics-scene.json',
                                  sha256=hashlib.sha256(self.payloads['physics-scene.json']).hexdigest(), kind='scene')
        # Keep world and native scene transforms aligned in the admitted document.
        native = json.loads(self.payloads['physics-scene.json'])
        next(n for n in native['nodes'] if n['id'] == 'ball')['transform']['translation'] = [3, 4, 5]
        self.payloads['physics-scene.json'] = canonical(native)
        self.world['scene'] = dict(id=native['id'], version=native['version'], path='physics-scene.json',
                                  sha256=hashlib.sha256(self.payloads['physics-scene.json']).hexdigest(), kind='scene')
        # Refresh the asset/scene/project closure hashes from the leaves up.
        for _ in range(5):
            for name, payload in list(self.payloads.items()):
                if not name.endswith('.json'): continue
                document = json.loads(payload)
                def refresh(value):
                    if isinstance(value, dict):
                        path = value.get('path')
                        if path in self.payloads and 'sha256' in value:
                            value['sha256'] = hashlib.sha256(self.payloads[path]).hexdigest()
                            if 'bytes' in value: value['bytes'] = len(self.payloads[path])
                        for child in value.values(): refresh(child)
                    elif isinstance(value, list):
                        for child in value: refresh(child)
                refresh(document)
                self.payloads[name] = canonical(document)
        native = next(json.loads(v) for k, v in self.payloads.items()
                      if k.endswith('.json') and json.loads(v).get('kind') == 'scene3d-scene')
        self.world['scene'] = dict(id=native['id'], version=native['version'], path='physics-scene.json',
                                  sha256=hashlib.sha256(self.payloads['physics-scene.json']).hexdigest(), kind='scene')
        self.world['assets'][0]['sha256'] = hashlib.sha256(self.payloads['ball.obj']).hexdigest()

    def test_real_transformed_sheet_preserves_indices_pins_and_world_edges(self):
        result = admit_cloth_topology(self.root, self.world, self.bundle, 'ball')
        self.assertEqual(result['triangles'], [[0, 1, 2], [0, 2, 3]])
        self.assertEqual(result['pinned_vertices'], [0, 3])
        self.assertEqual(result['pin_positions'], [[3., 4., 5.], [3., 4., 6.]])
        self.assertEqual(result['source']['path'], 'ball.obj')
        edges = {tuple(edge['vertices']): edge for edge in result['edges']}
        self.assertAlmostEqual(edges[(0, 2)]['length'], 5**0.5)
        self.assertEqual(edges[(0, 2)]['adjacent_faces'], [0, 1])
        self.assertEqual(result['work'], dict(vertices=4, triangles=2, edges=5, boundary_edges=4))

    def test_repeated_zero_area_isolated_inconsistent_and_nonmanifold_fail(self):
        cases = [
            ([(0, 0, 0), (1, 0, 0), (0, 0, 1), (-1, 0, 0), (0, 0, -1)],
             [(0, 1, 2), (0, 3, 4)]),
            ([(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1)], [(0, 1, 2), (0, 1, 2)]),
            ([(0, 0, 0), (1, 0, 0), (2, 0, 0), (1, 0, 1)], [(0, 1, 2), (1, 2, 3)]),
            ([(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1)], [(0, 1, 2)]),
            ([(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1)], [(0, 1, 2), (0, 1, 3)]),
            ([(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1)], [(0, 1, 2), (1, 0, 3), (0, 1, 3)]),
        ]
        for points, triangles in cases:
            with self.subTest(triangles=triangles):
                self._replace_ball(points, triangles)
                for name, data in self.payloads.items(): (self.root / name).write_bytes(data)
                bundle = load_project(self.root)
                with self.assertRaises(BackendError): admit_cloth_topology(self.root, self.world, bundle, 'ball')

    def test_stale_bytes_and_world_budget_reject_before_topology_allocation(self):
        (self.root / 'ball.obj').write_bytes((self.root / 'ball.obj').read_bytes() + b'\n')
        with self.assertRaises(BackendError): admit_cloth_topology(self.root, self.world, self.bundle, 'ball')
        (self.root / 'ball.obj').write_bytes(self.payloads['ball.obj'])
        self.world['budgets']['vertices'] = 3
        with self.assertRaises(BackendError): admit_cloth_topology(self.root, self.world, self.bundle, 'ball')


if __name__ == '__main__':
    unittest.main()
