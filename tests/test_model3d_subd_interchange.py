import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from subd_interchange import Cage, read_usda, write_usda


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

    def test_uncreased(self):
        self.cage.crease_chains = []
        self.cage.sharpnesses = []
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
