"""Bounded deterministic mug description and editable two-part mesh example.

Accepted clauses are `diameter of N mm|cm|m`, `height of N mm|cm|m`,
`wall thickness of N mm|cm|m`, `base thickness of N mm|cm|m`,
`handle size of N mm|cm|m`, and `material of ceramic|porcelain|steel`,
separated by semicolons. Example: `diameter of 90 mm; height of 100 mm;
wall thickness of 4 mm; base thickness of 5 mm; handle size of 35 mm;
material of ceramic`. Dimensions are meters internally and Y is up. The
handle is a separate editable mesh. Parts may intersect at both attachment
regions; this is not a fused or printable solid.
"""
from __future__ import annotations
import math
import re
import numpy as np
from rig_geometry import vertex_normals
from rig_models import Geometry, Mesh, validate_geometry
from scene3d_geometry import revolve

DEFAULTS = dict(diameter=.09, height=.10, wall=.004, base=.005, handle=.035, material='ceramic')
DEFAULT_SEED = 0
MATERIALS = {
 'ceramic': {'name':'ceramic','pbrMetallicRoughness':{'baseColorFactor':[.78,.32,.18,1.],'metallicFactor':0.,'roughnessFactor':.28}},
 'porcelain': {'name':'porcelain','pbrMetallicRoughness':{'baseColorFactor':[.92,.93,.88,1.],'metallicFactor':0.,'roughnessFactor':.2}},
 'steel': {'name':'steel','pbrMetallicRoughness':{'baseColorFactor':[.55,.58,.62,1.],'metallicFactor':.82,'roughnessFactor':.25}},
}
_NUM=r'([0-9]+(?:\.[0-9]+)?)'; _UNIT=r'(mm|cm|m)'
_CLAUSE=re.compile(rf'^(diameter|height|wall thickness|base thickness|handle size)\s*(?:of|=|:)\s*{_NUM}\s*{_UNIT}$',re.I)
_MATERIAL=re.compile(r'^material\s*(?:of|=|:)\s*(ceramic|porcelain|steel)$',re.I)

def _meters(value,unit): return float(value)*{'mm':.001,'cm':.01,'m':1.}[unit.lower()]

def parse_description(text, seed=DEFAULT_SEED):
    """Parse bounded semicolon-separated dimensions and a supported material."""
    if not isinstance(text,str) or not text.strip() or len(text)>512: raise ValueError('Description must be nonempty and at most 512 characters.')
    if type(seed) is not int or not 0<=seed<=2**31-1: raise ValueError('seed must be an integer in [0, 2147483647].')
    p=dict(DEFAULTS); seen=set(); names={'diameter':'diameter','height':'height','wall thickness':'wall','base thickness':'base','handle size':'handle'}
    clauses=[x.strip() for x in text.strip().rstrip('.').split(';')]
    if not 1<=len(clauses)<=8 or any(not x for x in clauses): raise ValueError('Use one to eight semicolon-separated mug clauses.')
    for clause in clauses:
        m=_CLAUSE.fullmatch(clause); mat=_MATERIAL.fullmatch(clause)
        if m:
            key=names[m.group(1).lower()]
            if key in seen: raise ValueError(f'Duplicate {key} clause.')
            p[key]=_meters(m.group(2),m.group(3))
        elif mat:
            key='material'
            if key in seen: raise ValueError('Duplicate material clause.')
            p[key]=mat.group(1).lower()
        else: raise ValueError(f'Unrecognized mug clause: {clause}')
        seen.add(key)
    d,h,w,b,handle=(p[k] for k in ('diameter','height','wall','base','handle'))
    if not (.01<=d<=1 and .02<=h<=1 and .0005<=w<=.05 and .0005<=b<=.1 and .005<=handle<=1): raise ValueError('Mug dimensions exceed their bounded per-field ranges.')
    if 2*w>=d or b>=h or w>=h-b or handle<=w or handle>2*h: raise ValueError('Contradictory wall, base, body, or handle dimensions.')
    p['seed']=seed
    p['parts']=['mug-body','mug-handle']
    attach_x=d/2-max(min(w*.35,handle*.12),.0005)*.28
    attach_y=h*.22
    p['attachments']=[{'id':'handle-lower','part':'mug-handle','target_part':'mug-body','position':[attach_x,-attach_y,0.]},
                      {'id':'handle-upper','part':'mug-handle','target_part':'mug-body','position':[attach_x,attach_y,0.]}]
    return p

def _mesh(name,positions,triangles,material):
    pos=np.asarray(positions,dtype=np.float64); tri=np.asarray(triangles,dtype=np.int64)
    return Mesh(name,pos,tri,material=material,attributes={'NORMAL':vertex_normals(pos,tri)},name=name)

def _handle(radius,reach,body_height,wall):
    # `reach` is the clear outward handle span from attachment to arch apex.
    end=body_height*.22; tube=max(min(wall*.35,reach*.12),.0005); rings=12
    attach_x=radius-tube*.28
    path=[(attach_x+reach*math.sin(math.pi*i/24),end*math.cos(math.pi*i/24),0.) for i in range(25)]
    v=[]; f=[]
    for i,point in enumerate(path):
        a=np.asarray(path[max(0,i-1)]); z=np.asarray(path[min(len(path)-1,i+1)]); tangent=z-a; tangent/=np.linalg.norm(tangent)
        normal=np.asarray([-tangent[1],tangent[0],0.]); binormal=np.asarray([0.,0.,1.])
        for j in range(rings):
            angle=2*math.pi*j/rings; q=np.asarray(point)+tube*(math.cos(angle)*normal+math.sin(angle)*binormal); v.append(q.tolist())
    for i in range(len(path)-1):
        for j in range(rings):
            a=i*rings+j; b=i*rings+(j+1)%rings; c=(i+1)*rings+(j+1)%rings; d=(i+1)*rings+j; f.extend(((a,b,c),(a,c,d)))
    low=len(v); v.append(path[0]); high=len(v); v.append(path[-1])
    for j in range(rings): f.extend(((low,(j+1)%rings,j),(high,(len(path)-1)*rings+j,(len(path)-1)*rings+(j+1)%rings)))
    return v,f

def build_mug(description,*,segments=48):
    """Return stable named body and handle meshes with separate materials."""
    if isinstance(description,str): p=parse_description(description)
    elif isinstance(description,dict):
        p=dict(DEFAULTS); p.update(description)
        # Validate through the same parameter constraints, including seed.
        q=dict(p); q.pop('seed',None)
        p=parse_description('; '.join([f'diameter of {q["diameter"]} m',f'height of {q["height"]} m',f'wall thickness of {q["wall"]} m',f'base thickness of {q["base"]} m',f'handle size of {q["handle"]} m',f'material of {q["material"]}']),seed=description.get('seed',DEFAULT_SEED))
    else: raise ValueError('Input must be a description string or parameter mapping.')
    if type(segments) is not int or not 12<=segments<=128: raise ValueError('segments must be an integer in [12, 128].')
    d,h,w,b,hs=(p[k] for k in ('diameter','height','wall','base','handle')); r=d/2
    body=revolve([(0,0),(r,0),(r,h),(r-w,h),(r-w,b),(0,b)],segments,closed=False)
    hp,hf=_handle(r,hs,h,w)
    mats=[dict(MATERIALS[p['material']]),dict(MATERIALS[p['material']])]; mats[1]['name']=p['material']+' handle'
    geometry=Geometry([_mesh('mug-body',body.vertices,body.triangles,0),_mesh('mug-handle',hp,hf,1)],materials=mats)
    validate_geometry(geometry)
    geometry.parameters={k:p[k] for k in ('diameter','height','wall','base','handle','material')}
    geometry.seed=p['seed']
    geometry.parts=list(p['parts'])
    geometry.attachments=[dict(x) for x in p['attachments']]
    return geometry
