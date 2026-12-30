"""Deterministic closed rock meshes in canonical meters with a documented ground pivot.

Material roughness controls glTF shading. Shape roughness independently controls
bounded radial displacement. The pivot is (0, 0, 0) at the center of the measured
lowest support plane; output geometry is translated so its minimum Y is zero.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
import numbers
import numpy as np
from rig_contracts import DEFAULT_LIMITS
from rig_errors import require
from rig_models import Geometry, Mesh, validate_geometry


@dataclass(frozen=True)
class RockParameters:
    width: float
    height: float
    depth: float
    material: str
    material_roughness: float
    shape_roughness: float
    resolution: int
    seed: int


@dataclass(frozen=True)
class Rock:
    geometry: Geometry
    parameters: RockParameters
    scale_evidence: dict
    part_id: str
    pivot: tuple[float, float, float]


def _number(v, name, lo, hi):
    require(isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_)) and math.isfinite(float(v))
            and lo <= float(v) <= hi, 'MODEL3D_PARAMETER', f'{name} is outside its finite supported range.')
    return float(v)


def parse_rock_description(description):
    """Parse mappings with explicit width, height and depth in meters."""
    require(isinstance(description, dict), 'MODEL3D_DESCRIPTION', 'Rock descriptions must be mappings.')
    data=dict(description)
    allowed={'width','height','depth','dimensions','material','material_roughness','shape_roughness','resolution','seed','limits'}
    require(not set(data)-allowed, 'MODEL3D_DESCRIPTION', 'Unsupported rock description field.')
    if 'dimensions' in data:
        require(not set(data).intersection({'width','height','depth'}), 'MODEL3D_DESCRIPTION',
                'dimensions conflicts with width, height or depth.')
        d=data.pop('dimensions')
        require(isinstance(d,(list,tuple)) and len(d)==3, 'MODEL3D_DESCRIPTION','dimensions must contain width, height and depth.')
        data.update(zip(('width','height','depth'),d))
    require(set(data)>={'width','height','depth'}, 'MODEL3D_DESCRIPTION','Explicit width, height and depth are required.')
    dims=[_number(data[k],k,1e-4,1e4) for k in ('width','height','depth')]
    material=data.get('material','stone')
    require(material in ('stone','granite','limestone','basalt','sandstone'), 'MODEL3D_MATERIAL','Unsupported rock material.')
    rough=_number(data.get('material_roughness',.85),'material_roughness',0,1)
    shape=_number(data.get('shape_roughness',.08),'shape_roughness',0,.3)
    resolution=data.get('resolution',16)
    require(type(resolution) is int and 4<=resolution<=128,'MODEL3D_PARAMETER','resolution must be an integer from 4 to 128.')
    seed=data.get('seed',0)
    require(type(seed) is int and -(2**31)<=seed<2**32,'MODEL3D_PARAMETER','seed must be a bounded integer.')
    return RockParameters(*dims,material,rough,shape,resolution,seed)


def generate_rock(description, *, limits=None):
    """Create a deterministic closed indexed mesh, retaining parameters and scale evidence."""
    p=parse_rock_description(description)
    if limits is None: limits=description.get('limits')
    l=dict(DEFAULT_LIMITS)
    if limits is not None:
        require(isinstance(limits,dict) and not set(limits)-set(l),'MODEL3D_PARAMETER','Unknown geometry budget.')
        l.update(limits)
    n=p.resolution; rings=n; count=2+n*(rings-1); tri_count=2*n*(rings-1)
    require(count<=l['vertices'] and tri_count<=l['triangles'] and count*96+tri_count*48<=l['memory_bytes'],
            'RIG_LIMIT_MEMORY','Resolution cannot fit the requested rock geometry budget.')
    pts=[[0.,1.,0.]]
    for j in range(1,rings):
        lat=math.pi*j/rings
        for i in range(n):
            lon=2*math.pi*i/n; idx=1+(j-1)*n+i
            digest=hashlib.sha256(f'rock-v1:{p.seed}:{idx}'.encode()).digest()
            jitter=(int.from_bytes(digest[:8],'big')/((1<<64)-1)*2-1)*p.shape_roughness
            radius=1+jitter
            pts.append([math.sin(lat)*math.cos(lon)*radius,math.cos(lat)*radius,math.sin(lat)*math.sin(lon)*radius])
    bottom=len(pts); pts.append([0.,-1.,0.])
    faces=[]
    for i in range(n): faces.append([0,1+(i+1)%n,1+i])
    for j in range(rings-2):
        a=1+j*n; b=a+n
        for i in range(n): faces.append([a+i,a+(i+1)%n,b+(i+1)%n,b+i])
    a=1+(rings-2)*n
    for i in range(n): faces.append([a+i,a+(i+1)%n,bottom])
    triangles=[]
    for f in faces:
        triangles.extend([f] if len(f)==3 else ([f[0],f[1],f[2]],[f[0],f[2],f[3]]))
    pos=np.asarray(pts,dtype=np.float64)
    target=np.asarray([p.width,p.height,p.depth]); measured=np.ptp(pos,axis=0)
    pos*=target/measured
    pos[:,1]-=pos[:,1].min()
    mesh=Mesh('rock',pos,np.asarray(triangles,dtype=np.int64),name='rock')
    colors={'stone':[.42,.39,.34,1.], 'granite':[.38,.4,.42,1.], 'limestone':[.68,.64,.52,1.], 'basalt':[.2,.22,.23,1.], 'sandstone':[.62,.38,.22,1.]}
    geometry=Geometry([mesh],[dict(name=p.material,pbrMetallicRoughness=dict(baseColorFactor=colors[p.material],metallicFactor=0.,roughnessFactor=p.material_roughness))])
    validate_geometry(geometry,l)
    evidence=dict(unit='m',requested_dimensions=target.tolist(),measured_dimensions=np.ptp(pos,axis=0).tolist(),
                  method='measured vertex bounds; independently normalized',pivot='ground support plane')
    return Rock(geometry,p,evidence,'rock',(0.,0.,0.))


def export_rock(rock, destination, *, format='glb', limits=None):
    """Export and independently reopen via the native interchange contract."""
    require(isinstance(rock,Rock),'MODEL3D_PARAMETER','Expected generated Rock.')
    from model3d_interchange import _export_mesh
    return _export_mesh(rock.geometry,destination,format=format,limits=limits,crease_angle_deg=None,report_topology=True)
