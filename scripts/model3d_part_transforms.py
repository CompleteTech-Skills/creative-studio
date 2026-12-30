"""Detached edits and evaluated views for static Model3D whole-mesh parts."""
from __future__ import annotations
from copy import deepcopy
import math, re
import numpy as np
from rig_errors import require
from rig_models import Geometry
from model3d_coordinates import transform_geometry

def _parts(asset):
    require(isinstance(asset,dict) and isinstance(asset.get('parts'),list),'MODEL3D_PART','Expected Model3DAsset parts.')
    ids=[p.get('id') for p in asset['parts'] if isinstance(p,dict)]
    require(len(ids)==len(asset['parts']) and all(isinstance(i,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}',i) for i in ids),'MODEL3D_PART','Invalid part ID.')
    require(len(ids)==len(set(ids)),'MODEL3D_PART','Duplicate part ID.')
    d={p['id']:p for p in asset['parts']}
    for p in d.values():
        require('parent' in p and (p['parent'] is None or
                isinstance(p['parent'],str) and p['parent'] in d),
                'MODEL3D_REFERENCE','Unknown or invalid parent.')
        _mat(p.get('local_transform'))
    for identifier in d:
        seen=set(); current=identifier
        while current is not None:
            require(current not in seen,'MODEL3D_CYCLE','Part hierarchy contains a cycle.')
            seen.add(current); current=d[current]['parent']
    return d

def _pre(asset,digest):
    require(isinstance(asset,dict),'MODEL3D_PART','Expected a Model3D asset record.')
    actual=asset.get('geometry',{}).get('sha256')
    require(isinstance(digest,str) and re.fullmatch('[0-9a-f]{64}',digest) and digest==actual,'MODEL3D_STALE','Source geometry digest differs.')
    require(not any(k in asset for k in ('rig','skeleton','skins','animations')),'MODEL3D_RIGGED','Rigged input is unsupported.')

def _q(q):
    try: raw=np.asarray(q)
    except (TypeError,ValueError,OverflowError): require(False,'MODEL3D_QUATERNION','Expected unit XYZW quaternion.')
    require(raw.shape==(4,) and raw.dtype.kind in 'fiu' and raw.dtype.kind!='b',
            'MODEL3D_QUATERNION','Expected numeric unit XYZW quaternion.')
    q=raw.astype(float); require(np.isfinite(q).all() and abs(np.linalg.norm(q)-1)<1e-6,'MODEL3D_QUATERNION','Expected unit XYZW quaternion.')
    x,y,z,w=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def _mat(t):
    require(isinstance(t,dict) and set(t)=={'translation','rotation','scale'},'MODEL3D_TRANSFORM','Expected translation, rotation, and scale only.')
    try: p0,s0=np.asarray(t['translation']),np.asarray(t['scale'])
    except (TypeError,ValueError,OverflowError): require(False,'MODEL3D_TRANSFORM','Transform must contain numeric vectors.')
    require(p0.dtype.kind in 'fiu' and s0.dtype.kind in 'fiu','MODEL3D_TRANSFORM','Transform must contain numeric vectors.')
    p,s=p0.astype(float),s0.astype(float)
    require(p.shape==(3,) and s.shape==(3,) and np.isfinite(p).all() and np.isfinite(s).all() and np.all(s>=1e-9),'MODEL3D_TRANSFORM','Transform is nonfinite or singular.')
    m=np.eye(4); m[:3,:3]=_q(t['rotation'])@np.diag(s); m[:3,3]=p
    require(np.isfinite(m).all(),'MODEL3D_TRANSFORM','Transform matrix must be finite.')
    return m

def _decomp(m):
    require(np.asarray(m).shape==(4,4) and np.isfinite(m).all(),'MODEL3D_TRANSFORM','Transform matrix must be finite affine 4x4.')
    a=m[:3,:3]; s=np.linalg.norm(a,axis=0); require(np.all(s>=1e-9),'MODEL3D_TRANSFORM','Singular transform.')
    r=a/s; require(np.allclose(r.T@r,np.eye(3),atol=1e-8) and np.linalg.det(r)>0,'MODEL3D_SHEAR','Transform contains unrepresentable shear or reflection.')
    tr=np.trace(r)
    if tr>0:
        k=math.sqrt(tr+1)*2; q=[(r[2,1]-r[1,2])/k,(r[0,2]-r[2,0])/k,(r[1,0]-r[0,1])/k,k/4]
    else:
        i=int(np.argmax(np.diag(r)))
        if i==0:
            k=math.sqrt(1+r[0,0]-r[1,1]-r[2,2])*2; q=[k/4,(r[0,1]+r[1,0])/k,(r[0,2]+r[2,0])/k,(r[2,1]-r[1,2])/k]
        elif i==1:
            k=math.sqrt(1+r[1,1]-r[0,0]-r[2,2])*2; q=[(r[0,1]+r[1,0])/k,k/4,(r[1,2]+r[2,1])/k,(r[0,2]-r[2,0])/k]
        else:
            k=math.sqrt(1+r[2,2]-r[0,0]-r[1,1])*2; q=[(r[0,2]+r[2,0])/k,(r[1,2]+r[2,1])/k,k/4,(r[1,0]-r[0,1])/k]
    return dict(translation=m[:3,3].tolist(),rotation=(np.asarray(q)/np.linalg.norm(q)).tolist(),scale=s.tolist())

def _world(d,i,cache=None):
    cache={} if cache is None else cache
    if i not in cache: cache[i]=_mat(d[i]['local_transform']) if d[i]['parent'] is None else _world(d,d[i]['parent'],cache)@_mat(d[i]['local_transform'])
    require(np.isfinite(cache[i]).all(),'MODEL3D_TRANSFORM','Composed world transform is not finite.')
    return cache[i]

def _desc(d,i):
    out=[i]
    for k,p in d.items():
        if p['parent']==i: out.extend(_desc(d,k))
    return out

def _bindings(d):
    owners={}
    for p in d.values():
        require(not p.get('mesh_regions'),'MODEL3D_REGION','Regional bindings are unsupported.')
        for m in p.get('mesh_ids',[]):
            require(m not in owners,'MODEL3D_BINDING','Ambiguous whole-mesh ownership.'); owners[m]=p['id']
    return owners

def edit_part(asset,part_id,expected_digest,*,local_transform=None,pivot_m=None,rotation_delta=None):
    _pre(asset,expected_digest); d=_parts(asset); _bindings(d); require(part_id in d,'MODEL3D_REFERENCE','Unknown part ID.')
    require(any(x is not None for x in (local_transform,pivot_m,rotation_delta)),'MODEL3D_EDIT','No edit supplied.')
    out=deepcopy(asset); p=next(x for x in out['parts'] if x['id']==part_id)
    if local_transform is not None: _mat(local_transform); p['local_transform']=deepcopy(local_transform)
    if pivot_m is not None:
        try: raw=np.asarray(pivot_m)
        except (TypeError,ValueError,OverflowError): require(False,'MODEL3D_PIVOT','Pivot must be finite 3-vector.')
        require(raw.dtype.kind in 'fiu','MODEL3D_PIVOT','Pivot must be a numeric 3-vector.')
        v=raw.astype(float)
        require(v.shape==(3,) and np.isfinite(v).all(),'MODEL3D_PIVOT','Pivot must be finite 3-vector.'); p['pivot_m']=v.tolist()
    if rotation_delta is not None:
        dlt=_q(rotation_delta); old=p['local_transform']; scale=np.asarray(old['scale'],float)
        # The delta is expressed in the part's local axes. Keep the declared
        # pivot's current parent-space point fixed, including any existing scale.
        old_linear=_q(old['rotation'])@np.diag(scale)
        pivot=np.asarray(p['pivot_m'],float)
        new_rotation=_q(old['rotation'])@dlt
        new_linear=new_rotation@np.diag(scale)
        fixed_point=np.asarray(old['translation'],float)+old_linear@pivot
        m=np.eye(4); m[:3,:3]=new_linear
        p['local_transform']={'translation':(fixed_point-new_linear@pivot).tolist(),'rotation':_decomp(m)['rotation'],'scale':scale.tolist()}
    out['repair_history'].append({'changed_parts':_desc(_parts(out),part_id),'reason':'static part transform edit','tools':[{'name':'model3d_part_transforms','version':'1.0.0'}],'evidence':[]})
    return out

def reparent_part(asset,part_id,new_parent_id,expected_digest):
    _pre(asset,expected_digest); d=_parts(asset); _bindings(d)
    require(part_id in d and (new_parent_id is None or new_parent_id in d),'MODEL3D_REFERENCE','Unknown part or parent.')
    require(new_parent_id not in _desc(d,part_id),'MODEL3D_CYCLE','Reparenting creates a cycle.')
    w=_world(d,part_id); pw=np.eye(4) if new_parent_id is None else _world(d,new_parent_id)
    try: local=np.linalg.inv(pw)@w
    except np.linalg.LinAlgError: require(False,'MODEL3D_TRANSFORM','Parent is singular.')
    out=deepcopy(asset); p=next(x for x in out['parts'] if x['id']==part_id); p['parent']=new_parent_id; p['local_transform']=_decomp(local)
    out['repair_history'].append({'changed_parts':_desc(d,part_id),'reason':'world-preserving static reparent','tools':[{'name':'model3d_part_transforms','version':'1.0.0'}],'evidence':[]})
    return out

def evaluated_geometry(asset,geometry,*,limits=None):
    require(isinstance(geometry,Geometry),'MODEL3D_GEOMETRY','Expected unrigged Geometry.')
    require(isinstance(asset,dict),'MODEL3D_PART','Expected a Model3D asset record.')
    _pre(asset,asset.get('geometry',{}).get('sha256')); d=_parts(asset); owners=_bindings(d); actual={m.id for m in geometry.meshes}
    require(set(owners)<=actual,'MODEL3D_BINDING','Part references missing mesh.')
    out=deepcopy(geometry)
    for i,m in enumerate(out.meshes):
        if m.id in owners:
            # Keep the original material table and auxiliary geometry payloads so
            # a mesh's material index remains valid during validation.
            isolated=Geometry([m],materials=deepcopy(out.materials),images=deepcopy(out.images),
                              textures=deepcopy(out.textures),samplers=deepcopy(out.samplers),
                              extensions_used=deepcopy(out.extensions_used))
            out.meshes[i]=transform_geometry(isolated,_world(d,owners[m.id]),limits=limits).meshes[0]
    return out
