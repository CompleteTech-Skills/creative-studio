"""Actual native-format decode and resource-bound tests; no fake solver positives."""
import gzip
import math
from pathlib import Path
import struct
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import physics_backends as core
from physics_liquid_mesh import decode_bobj,canonical_vertices,measurements,LiquidMeshError
from physics_liquid_validation import verify_geometry


def encoded(vertices,triangles,*,mtime=0):
    return gzip.compress(struct.pack('<i',len(vertices))+b''.join(struct.pack('<3f',*v) for v in vertices)+
        struct.pack('<i',len(vertices))+b''.join(struct.pack('<3f',0,0,1) for _ in vertices)+
        struct.pack('<i',len(triangles))+b''.join(struct.pack('<3i',*v) for v in triangles),mtime=mtime)


def verify_pair(first,second):
    """Exercise geometry validation with two encoded surfaces and matching samples."""
    domain=dict(size=[1,1,1],transform=dict(translation=[0,0,0]))
    world=dict(frame_range=dict(end=2),components=[domain],budgets=dict(vertices=9,triangles=3))
    files={};samples=[]
    for i,payload in enumerate((first,second)):
        mesh=decode_bobj(payload)
        samples.append(dict(frame=i,vertices=canonical_vertices(mesh,domain),triangles=mesh['triangles']))
        files[f'cache/mesh/fluid_mesh_{i+1:04d}.bobj.gz']=payload
        files[f'cache/data/fluid_data_{i+1:04d}.vdb']=b' BDV'+bytes(60)
    files['mesh-samples.json']=core.canonical(dict(samples=samples))
    files['replay-mesh-samples.json']=core.canonical(dict(samples=samples[::-1]))

    class Reader:
        def read(self,name,limit):
            return files[name]

    return verify_geometry(Reader(),world)['samples']


class NativeLiquidMeshTests(unittest.TestCase):
    def test_evolution_uses_positions_and_topology_independent_of_gzip_timestamps(self):
        vertices=[[x,y,0] for x in range(3) for y in range(3)]
        triangles=[[0,1,3],[2,4,8],[5,6,7]]
        first,second=[encoded(vertices,triangles,mtime=t) for t in (1,2)]
        self.assertNotEqual(first,second)
        with self.assertRaisesRegex(core.BackendError,'mesh did not evolve'):
            verify_pair(first,second)
        moved=encoded([[0,0,1]]+vertices[1:],triangles,mtime=1)
        reconnected=encoded(vertices,[[0,1,4]]+triangles[1:],mtime=1)
        for change in (moved,reconnected):
            start,end=verify_pair(first,change)
            self.assertEqual(start['mesh_sha256'],core.digest(first))
            self.assertNotEqual(start['geometry_sha256'],end['geometry_sha256'])

    def test_valid_triangle_is_decoded_with_explicit_inverse_basis(self):
        mesh=decode_bobj(encoded([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]]))
        positions=canonical_vertices(mesh,dict(size=[3,3,3],transform=dict(translation=[1,2,3])))
        self.assertEqual(positions,[[1,2,3],[4,2,3],[1,2,0]])
        self.assertEqual(measurements(positions,mesh['triangles'])['bounds'],[[1,2,0],[4,2,3]])

    def test_empty_cache_mesh_is_valid_but_not_a_liquid_readiness_claim(self):
        mesh=decode_bobj(encoded([],[]));self.assertEqual(measurements(**mesh)['vertex_count'],0)

    def test_corrupt_nonfinite_or_invalid_indices_fail(self):
        good=encoded([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]])
        for payload in (good[:-1],good+b'junk',good+good,encoded([[math.inf,0,0],[1,0,0],[0,1,0]],[[0,1,2]]),
            encoded([[0,0,0],[1,0,0],[0,1,0]],[[0,1,3]]),encoded([[0,0,0],[1,0,0],[0,1,0]],[[0,0,2]])):
            with self.subTest(size=len(payload)),self.assertRaises(LiquidMeshError):decode_bobj(payload)

    def test_header_and_decompression_counts_are_bounded(self):
        good=encoded([[0,0,0],[1,0,0],[0,1,0]],[[0,1,2]])
        for limits in [dict(max_vertices=2),dict(max_triangles=0),dict(max_expanded_bytes=16)]:
            with self.assertRaises(LiquidMeshError):decode_bobj(good,**limits)
        with self.assertRaises(LiquidMeshError):decode_bobj(gzip.compress(struct.pack('<i',2**31-1)))
        with self.assertRaises(LiquidMeshError):decode_bobj(gzip.compress(b'x'*100000),max_expanded_bytes=1000)
