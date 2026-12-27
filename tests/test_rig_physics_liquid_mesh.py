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


def vdb_container():
    """Three structural grid records with opaque topology and buffer bytes."""
    def string(value):
        return struct.pack('<I',len(value))+value
    data=struct.pack('<QIIIB',0x56444220,224,12,0,1)+b'12345678-1234-1234-1234-123456789abc'
    data+=struct.pack('<I',1)+string(b'author')+string(b'string')+string(b'test')+struct.pack('<I',3)
    for name in (b'phi',b'particles',b'vel'):
        tree=b'Tree_ptdataidx32_5_4_3_HalfFloat' if name==b'particles' else b'Tree_float_5_4_3'
        data+=string(name)+string(tree)+string(b'')
        start=len(data)+24
        topology=struct.pack('<II',2,1)+string(b'name')+string(b'string')+string(name)
        topology+=string(b'UniformScaleMap')+struct.pack('<15d',*([1.]*15))
        children=int(name==b'vel')
        topology+=struct.pack('<IIII',1,0,0,children)+bytes(64*children)
        block=start+len(topology)
        buffers=bytes(2) if name==b'particles' else bytes(32*children)
        data+=struct.pack('<qqq',start,block,block+len(buffers))+topology+buffers
    return data


def verify_pair(first,second,data=None):
    """Exercise geometry validation with two encoded surfaces and matching samples."""
    domain=dict(size=[1,1,1],transform=dict(translation=[0,0,0]))
    world=dict(frame_range=dict(end=2),components=[domain],budgets=dict(vertices=9,triangles=3))
    files={};samples=[]
    for i,payload in enumerate((first,second)):
        mesh=decode_bobj(payload)
        samples.append(dict(frame=i,vertices=canonical_vertices(mesh,domain),triangles=mesh['triangles']))
        files[f'cache/mesh/fluid_mesh_{i+1:04d}.bobj.gz']=payload
        files[f'cache/data/fluid_data_{i+1:04d}.vdb']=vdb_container() if data is None else data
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

    def test_vdb_requires_bounded_header_descriptors_and_grid_extents(self):
        vertices=[[x,y,0] for x in range(3) for y in range(3)]
        first=encoded(vertices,[[0,1,3]])
        second=encoded([[0,0,1]]+vertices[1:],[[0,1,3]])
        data=vdb_container()
        def replace(offset,field):
            return data[:offset]+field+data[offset+len(field):]
        offsets=data.rindex(b'Tree_float_5_4_3')+len(b'Tree_float_5_4_3')+4
        start,block,end=struct.unpack_from('<qqq',data,offsets)
        count=data.index(b'phi')-8
        cases=[b' BDV'+bytes(60),data[:64],data[:-1],data+b'x',replace(8,bytes(4)),
               replace(20,b'\0'),replace(21,b'!'),replace(57,b'\xff'*4),replace(count,bytes(4)),
               replace(count+4,b'\xff'*4),replace(data.index(b'vel'),b'phi'),replace(start+4,b'\xff'*4),
               replace(start,b'\xff'*4),replace(block-80,bytes(4)),replace(block-68,b'\xff'*4)]
        for positions in [(start-1,block,end),(start,start,end),(start,end+1,end),(start,block,end+1)]:
            cases.append(replace(offsets,struct.pack('<qqq',*positions)))
        for i,invalid in enumerate(cases):
            with self.subTest(case=i),self.assertRaisesRegex(core.BackendError,'OpenVDB'):
                verify_pair(first,second,invalid)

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
