"""Independent actual liquid geometry checks shared by run and cache admission."""
import math
import re
import struct

import physics_backends as core
from physics_liquid_mesh import decode_bobj,canonical_vertices,measurements,LiquidMeshError


def validate_vdb(data):
    """Check the seekable OpenVDB 12 archive emitted by Blender 4.5.3.

    Follow Archive::write and GridDescriptor::writeStreamPos. Topology and
    voxel buffers remain opaque, including empty grids with no leaf buffers.
    """
    pos=0
    limit=len(data)

    def check(condition):
        core.require(condition,'PHYSICS_CACHE_CORRUPT','Malformed native OpenVDB liquid data.')

    def take(size):
        nonlocal pos
        check(size<=limit-pos)
        pos+=size
        return memoryview(data)[pos-size:pos]

    def uint():
        return struct.unpack('<I',take(4))[0]

    def name():
        size=uint()
        check(0<size<=1024)
        value=bytes(take(size))
        check(b'\0' not in value)
        return value

    def metadata():
        count=uint()
        check(count<=256)
        keys=set()
        for _ in range(count):
            key=name()
            check(key not in keys)
            keys.add(key)
            name()  # metadata type
            take(uint())

    check(struct.unpack('<QIIIB',take(21))==(0x56444220,224,12,0,1))
    check(re.fullmatch(rb'[a-fA-F0-9]{8}(-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}',take(36)))
    metadata()
    grids=uint()
    check(1<=grids<=64)
    names=set()
    for _ in range(grids):
        grid=name()
        check(grid not in names)
        names.add(grid)
        tree=name()
        check(re.fullmatch(rb'Tree_(float|vec3s|int32|ptdataidx32)_5_4_3(_HalfFloat)?',tree))
        check(uint()==0)  # Mantaflow writes independent grids, no instance parent.
        start,blocks,end=struct.unpack('<qqq',take(24))
        check(pos==start<blocks<=end<=len(data))
        limit=blocks
        check(uint() in (0,1,2,3,4,6))  # active mask with optional ZIP or Blosc
        metadata()
        check(name()==b'UniformScaleMap')
        take(5*3*8)  # ScaleMap serializes five Vec3d values.
        check(uint()==1)  # TreeBase buffer count
        width=12 if tree.startswith(b'Tree_vec3s_') else 4
        take(width)  # root background
        tiles,children=uint(),uint()
        take(tiles*(12+width+1))  # coordinates, value, active flag
        # Point grids prefix their buffers with a uint16 pass count, even if empty.
        prefix=2 if tree.startswith(b'Tree_ptdataidx32_') else 0
        check(blocks+prefix<=end)
        if children:
            check(children*12<=blocks-pos)  # at least one coordinate per child
        else:
            check(pos==blocks and blocks+prefix==end)
        limit=len(data)
        pos=end
    check(pos==len(data))


def validate_samples(value,world,*,reverse=False):
    frames=world['frame_range']['end']
    core.require(type(value) is dict and set(value)=={'samples'} and type(value['samples']) is list and len(value['samples'])==frames,
        'PHYSICS_CACHE_CORRUPT','Incomplete native liquid mesh samples.')
    order=list(reversed(range(frames))) if reverse else list(range(frames))
    result={}
    for expected,sample in zip(order,value['samples']):
        core.require(type(sample) is dict and set(sample)=={'frame','vertices','triangles'} and type(sample['frame']) is int and sample['frame']==expected,
            'PHYSICS_CACHE_CORRUPT','Native liquid samples are misordered or malformed.')
        vertices=sample['vertices'];triangles=sample['triangles']
        core.require(type(vertices) is list and type(triangles) is list and len(vertices)<=min(100000,world['budgets']['vertices']) and
            len(triangles)<=min(200000,world['budgets']['triangles']),'PHYSICS_CACHE_CORRUPT','Liquid sample geometry count exceeds admission.')
        core.require(all(type(v) is list and len(v)==3 and all(type(x) in (int,float) and math.isfinite(x) and abs(x)<=2000 for x in v) for v in vertices),
            'PHYSICS_CACHE_CORRUPT','Nonfinite or unbounded liquid mesh positions.')
        core.require(all(type(t) is list and len(t)==3 and all(type(x) is int and 0<=x<len(vertices) for x in t) and len(set(t))==3 for t in triangles),
            'PHYSICS_CACHE_CORRUPT','Invalid liquid mesh topology.')
        result[expected]=sample
    return result


def _vertex_error(vertices,evaluated,translation):
    # Blender stores the domain center and the translated world position as
    # float32. Allow half a float32 spacing at the latter, per coordinate.
    center_error=[struct.unpack('<f',struct.pack('<f',x))[0]-x for x in translation]
    maximum=0.
    for expected,actual in zip(vertices,evaluated):
        for a,b,offset in zip(expected,actual,center_error):
            error=abs(a-b)
            maximum=max(maximum,error)
            if error>2e-5:
                translated=a+offset
                half_spacing=math.ldexp(1.,math.frexp(translated)[1]-25) if translated else 0.
                core.require(abs(translated-b)<=2e-5+half_spacing,
                    'PHYSICS_CACHE_CORRUPT','Native liquid cache and evaluated coordinates disagree.')
    return maximum


def _has_area(a,b,c):
    # At least one component of (b-a) cross (c-a) must be nonzero.
    x,y,z=b[0]-a[0],b[1]-a[1],b[2]-a[2]
    u,v,w=c[0]-a[0],c[1]-a[1],c[2]-a[2]
    return y*w!=z*v or z*u!=x*w or x*v!=y*u


def _surface(vertices,triangles,*,local=None):
    # Test BOBJ faces before translation can round collinear points off the line.
    points=vertices if local is None else local
    faces=[face for face in triangles if _has_area(points[face[0]],points[face[1]],points[face[2]])]
    used={index for face in faces for index in face}
    if len(used)==len(vertices):
        return vertices,faces
    remap={old:new for new,old in enumerate(sorted(used))}
    return [vertices[i] for i in remap],[[remap[i] for i in face] for face in faces]


def _surface_digest(vertices,triangles):
    """Ignore storage order while retaining face multiplicity and winding."""
    points=[tuple(float(x) or 0. for x in vertex) for vertex in vertices]
    ordered=sorted(points)
    # Give coincident points the same label regardless of their original indices.
    labels={point:i for i,point in enumerate(ordered)}
    indices=[labels[point] for point in points]
    faces=[]
    for i,j,k in triangles:
        a,b,c=indices[i],indices[j],indices[k]
        faces.append(min((a,b,c),(b,c,a),(c,a,b)))
    return core.digest(core.canonical(dict(vertices=ordered,triangles=sorted(faces))))


def verify_geometry(reader,world,*,vdb_sha256,bobj_sha256,require_replay=True):
    native=validate_samples(core.parse(reader.read('mesh-samples.json',64*1024**2)),world)
    frames={str(frame) for frame in native}
    for label,hashes in (('OpenVDB',vdb_sha256),('BOBJ',bobj_sha256)):
        core.require(type(hashes) is dict and hashes.keys()==frames,
            'PHYSICS_CACHE_CORRUPT','Liquid '+label+' digest inventory differs.')
    names=reader.names()
    paths={frame:f'cache/mesh/fluid_mesh_{frame+1:04d}.bobj.gz' for frame in native}
    volumes={frame:f'cache/data/fluid_data_{frame+1:04d}.vdb' for frame in native}
    core.require({name for name in names if name.startswith('cache/mesh/') and name.endswith('.bobj.gz')}==set(paths.values()),
        'PHYSICS_CACHE_CORRUPT','Liquid BOBJ frame inventory differs.')
    core.require({name for name in names if name.startswith('cache/data/') and name.endswith('.vdb')}==set(volumes.values()),
        'PHYSICS_CACHE_CORRUPT','Liquid OpenVDB frame inventory differs.')
    replay=validate_samples(core.parse(reader.read('replay-mesh-samples.json',64*1024**2)),world,reverse=True) if require_replay else None
    d=world['components'][0];reports=[];evaluated_digests=set()
    nontrivial=False
    for frame,sample in native.items():
        path=paths[frame]
        payload=reader.read(path,16*1024**2)
        mesh_sha256=core.digest(payload)
        core.require(bobj_sha256[str(frame)]==mesh_sha256,
            'PHYSICS_CACHE_CORRUPT','Liquid BOBJ digest differs: '+path)
        try:
            mesh=decode_bobj(payload,max_vertices=min(100000,world['budgets']['vertices']),max_triangles=min(200000,world['budgets']['triangles']))
        except LiquidMeshError as exc:
            raise core.BackendError('PHYSICS_CACHE_CORRUPT','Invalid native liquid mesh: '+str(exc)) from exc
        vertices=canonical_vertices(mesh,d)
        core.require(mesh['triangles']==sample['triangles'] and len(vertices)==len(sample['vertices']),
            'PHYSICS_CACHE_CORRUPT','Native cache and evaluated liquid mesh topology disagree.')
        error=_vertex_error(vertices,sample['vertices'],d['transform']['translation'])
        if replay is not None:
            core.require(replay[frame]==sample,'PHYSICS_CACHE_CORRUPT','Reopening the native cache changed liquid geometry.')
        volume=volumes[frame]
        data=reader.read(volume,core.MAX_CACHE_BYTES)
        core.require(vdb_sha256[str(frame)]==core.digest(data),
            'PHYSICS_CACHE_CORRUPT','Liquid OpenVDB digest differs: '+volume)
        validate_vdb(data)
        # Render visibility follows the full sampled topology, before area filtering.
        empty_frame=not mesh['triangles'] and not sample['triangles'] and (replay is None or not replay[frame]['triangles'])
        # Filter independently so rounding in one mesh cannot make the other move.
        vertices,triangles=_surface(vertices,mesh['triangles'],local=mesh['vertices'])
        evaluated,faces=_surface(sample['vertices'],sample['triangles'])
        if len(vertices)>8 and len(evaluated)>8:
            nontrivial=True
        # Gzip headers and compression can vary for identical surfaces.
        geometry_sha256=_surface_digest(vertices,triangles)
        evaluated_digests.add(_surface_digest(evaluated,faces))
        reports.append(dict(frame=frame,mesh_sha256=mesh_sha256,geometry_sha256=geometry_sha256,
            native_vertex_error=error,empty_frame=empty_frame,**measurements(vertices,triangles)))
    core.require(nontrivial,'PHYSICS_OUTPUT_MISSING','Native liquid never produced a nontrivial surface.')
    core.require(len({r['geometry_sha256'] for r in reports})>1,'PHYSICS_OUTPUT_MISSING','Native liquid mesh did not evolve.')
    core.require(len(evaluated_digests)>1,
        'PHYSICS_OUTPUT_MISSING','Evaluated liquid mesh did not evolve.')
    return dict(protocol=1,independent_decoder='gzip-BOBJECT',reopened_geometry_verified=bool(require_replay),samples=reports,
        maximum_native_vertex_error=max(r['native_vertex_error'] for r in reports),mass_conservation='not established')
