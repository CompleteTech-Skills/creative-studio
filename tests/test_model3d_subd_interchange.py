import sys
import unittest
from enum import Enum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from subd_interchange import Cage, MAX_FLOAT32, read_usda, write_usda


class SubdInterchangeTest(unittest.TestCase):
    def setUp(self):
        self.cage = Cage(points=[(0, 0, 0), (1, 0, 0), (2, 0, 0),
                                 (0, 1, 0), (1, 1, 0), (2, 1, 0)],
                         face_counts=[4, 4], face_indices=[0, 1, 4, 3, 1, 2, 5, 4],
                         crease_chains=[[0, 1, 4], [2, 5]], sharpnesses=[2.5, 7.0],
                         meters_per_unit=0.01, up_axis='Z')

    def test_roundtrip_and_determinism(self):
        text = write_usda(self.cage)
        self.assertEqual(text, write_usda(self.cage))
        self.assertEqual(read_usda(text), self.cage)
        self.assertIn('uniform token subdivisionScheme = "catmullClark"', text)
        self.assertIn('int[] creaseLengths = [3, 2]', text)

    def test_string_enum_up_axis_roundtrip(self):
        class Axis(str, Enum):
            Y = 'Y'
            Z = 'Z'

        for axis in Axis:
            with self.subTest(axis=axis):
                self.cage.up_axis = axis
                text = write_usda(self.cage)
                self.assertIn(f'upAxis = "{axis.value}"', text)
                self.assertEqual(read_usda(text), self.cage)

    def test_uncreased(self):
        self.cage.crease_chains = []
        self.cage.sharpnesses = []
        self.assertEqual(read_usda(write_usda(self.cage)), self.cage)

    def test_near_limit_roundtrip(self):
        count = 24999
        cage = Cage(points=[p for _ in range(count) for p in
                            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]],
                    face_counts=[4] * count, face_indices=list(range(count * 4)),
                    crease_chains=[], sharpnesses=[])
        self.assertEqual(read_usda(write_usda(cage)), cage)

    def test_repeated_face_vertex_rejected_on_both_paths(self):
        text = write_usda(self.cage)
        self.cage.face_indices[:4] = [0, 1, 4, 1]
        with self.assertRaisesRegex(ValueError, 'distinct'):
            write_usda(self.cage)
        with self.assertRaisesRegex(ValueError, 'distinct'):
            read_usda(text.replace('0, 1, 4, 3, 1, 2, 5, 4',
                                   '0, 1, 4, 1, 1, 2, 5, 4'))

    def test_invalid_topology_on_both_paths(self):
        cases = [
            ('edge incidence', 5, [[0, 1, 2], [1, 0, 3], [0, 1, 4]]),
            ('winding', 4, [[0, 1, 2], [0, 1, 3]]),
            ('boundary', 5, [[0, 1, 2], [0, 3, 4]]),
            ('disconnected fan', 7, [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3],
                                     [0, 5, 4], [0, 4, 6], [4, 5, 6], [5, 0, 6]]),
            ('unused vertex', 4, [[0, 1, 2]]),
        ]
        for label, count, faces in cases:
            with self.subTest(label=label):
                cage = Cage([(0, 0, 0)] * count, [len(f) for f in faces],
                            [v for f in faces for v in f], [], [])
                with self.assertRaises(ValueError):
                    write_usda(cage)
                # Construct independently because the writer rejects this cage.
                text = ("#usda 1.0\n(metersPerUnit = 1 upAxis = \"Y\")\n"
                        "def Mesh \"Cage\" {\n"
                        f"point3f[] points = [{', '.join('(0,0,0)' for _ in cage.points)}]\n"
                        f"int[] faceVertexCounts = {cage.face_counts}\n"
                        f"int[] faceVertexIndices = {cage.face_indices}\n"
                        'uniform token subdivisionScheme = "catmullClark"\n}\n')
                with self.assertRaises(ValueError):
                    read_usda(text)

    def test_duplicate_crease_edges_on_both_paths(self):
        for chains in ([[0, 1, 4], [4, 1]], [[0, 1, 0]]):
            with self.subTest(chains=chains):
                self.setUp()
                text = write_usda(self.cage)
                self.cage.crease_chains = chains
                self.cage.sharpnesses = [2.5] * len(chains)
                with self.assertRaisesRegex(ValueError, 'duplicate crease'):
                    write_usda(self.cage)
                indices = [v for chain in chains for v in chain]
                text = text.replace('creaseIndices = [0, 1, 4, 2, 5]', f'creaseIndices = {indices}')
                text = text.replace('creaseLengths = [3, 2]', f'creaseLengths = {[len(c) for c in chains]}')
                text = text.replace('creaseSharpnesses = [2.5, 7.0]', f'creaseSharpnesses = {self.cage.sharpnesses}')
                with self.assertRaisesRegex(ValueError, 'duplicate crease'):
                    read_usda(text)

    def test_negative_underflow_sharpness_rejected(self):
        text = write_usda(self.cage)
        with self.assertRaises(ValueError):
            read_usda(text.replace('creaseSharpnesses = [2.5, 7.0]',
                                   'creaseSharpnesses = [-1e-400, 7.0]'))
        self.assertEqual(read_usda(text.replace('2.5, 7.0', '1e-400, 7.0')).sharpnesses[0], 0.0)

    def test_float32_range_on_both_paths(self):
        for field, old, new in [('points', '(0, 0, 0)', '(1e40, 0, 0)'),
                                ('sharpnesses', '[2.5, 7.0]', '[1e40, 7.0]')]:
            with self.subTest(field=field):
                self.setUp()
                text = write_usda(self.cage)
                if field == 'points':
                    self.cage.points[0] = (1e40, 0, 0)
                else:
                    self.cage.sharpnesses[0] = 1e40
                with self.assertRaisesRegex(ValueError, 'float32'):
                    write_usda(self.cage)
                with self.assertRaisesRegex(ValueError, 'float32'):
                    read_usda(text.replace(old, new, 1))
        self.setUp()
        self.cage.points[0] = (-MAX_FLOAT32, 0, 0)
        self.cage.sharpnesses[0] = MAX_FLOAT32
        self.cage.meters_per_unit = 1e40
        self.assertEqual(read_usda(write_usda(self.cage)), self.cage)

    def test_independent_usda(self):
        text = '''#usda 1.0
(
    upAxis = "Y"
    metersPerUnit = 1
)
def Mesh "Patch" {
    point3f[] points = [(0,0,0), (1,0,0), (1,1,0), (0,1,0)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0,1,2,3]
    uniform token subdivisionScheme = "catmullClark"
    int[] creaseIndices = [0, 1, 2]
    int[] creaseLengths = [3]
    float[] creaseSharpnesses = [4.5]
}
'''
        cage = read_usda(text)
        self.assertEqual(cage.face_indices, [0, 1, 2, 3])
        self.assertEqual(cage.crease_chains, [[0, 1, 2]])
        self.assertEqual(cage.sharpnesses, [4.5])
        self.assertEqual(cage.up_axis, 'Y')
        with self.assertRaisesRegex(ValueError, 'crease'):
            read_usda(text.replace('creaseLengths = [3]', 'creaseLengths = [2]'))

    def test_invalid_cages(self):
        cases = [dict(face_counts=[3, 4]), dict(face_indices=[0, 1, 4, 99, 1, 2, 5, 4]),
                 dict(points=[(float('nan'), 0, 0)] * 6),
                 dict(crease_chains=[[0, 2]], sharpnesses=[1]),
                 dict(crease_chains=[[0]], sharpnesses=[1]),
                 dict(sharpnesses=[-1, 2]), dict(sharpnesses=[1]),
                 dict(sharpnesses=[float('inf'), 1]), dict(meters_per_unit=0),
                 dict(up_axis='X')]
        for changes in cases:
            with self.subTest(changes=changes):
                for key, value in changes.items():
                    setattr(self.cage, key, value)
                with self.assertRaises(ValueError):
                    write_usda(self.cage)
                self.setUp()

    def test_unsupported_and_bounded_input(self):
        text = write_usda(self.cage)
        for bad in [text.replace('catmullClark', 'bilinear'),
                    text.replace('def Mesh', 'def Xform'),
                    text.replace('point3f[] points', 'point3f[] points.timeSamples'),
                    text + '\ndef Mesh "Other" {}',
                    text.replace('int[] creaseLengths', 'int[] unknown'),
                    '#usda 1.0\n' + ' ' * (2 * 1024 * 1024)]:
            with self.subTest(bad=bad[:100]):
                with self.assertRaises(ValueError):
                    read_usda(bad)


if __name__ == '__main__':
    unittest.main()
