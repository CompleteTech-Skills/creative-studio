"""Deterministic desk lamp generator for a deliberately narrow text form.

Syntax: ``desk-lamp key=value ...``. Supported keys are base_radius,
base_height, arm_length, upper_length, shade_radius, bulb_radius,
elbow_angle_deg, four material names, seed and segments. Dimensions are meters,
angles degrees, and the bulb is geometry only. Coordinates are Y-up.
"""
from __future__ import annotations
import math, re, shlex
from pathlib import Path
import numpy as np
from model3d_primitives import primitive
from rig_errors import require
from rig_models import Geometry, Mesh, validate_geometry

_DEFAULT = {'base_radius':.07,'base_height':.025,'arm_length':.30,'upper_length':.25,
 'shade_radius':.065,'bulb_radius':.025,'elbow_angle_deg':35.,'base_material':'matte-black',
 'arm_material':'brushed-aluminum','shade_material':'warm-white','bulb_material':'opal','seed':0,'segments':24}
_KEYS=set(_DEFAULT)

def _parse(text):
    require(isinstance(text,str) and len(text)<=4096,'MODEL3D_PARAMETER','Lamp description must be bounded text.')
    try: words=shlex.split(text)
    except ValueError: require(False,'MODEL3D_PARAMETER','Malformed lamp description.')
    require(words and words.pop(0)=='desk-lamp','MODEL3D_PARAMETER','Description must begin with desk-lamp.')
    values=dict(_DEFAULT); seen=set()
    for word in words:
        require('=' in word,'MODEL3D_PARAMETER','Lamp fields must use key=value form.')
        key,value=word.split('=',1)
        require(key in _KEYS and key not in seen,'MODEL3D_PARAMETER','Unsupported or repeated lamp field.')
        seen.add(key)
        if key.endswith('_material'):
            require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}',value) is not None,'MODEL3D_PARAMETER','Material names must be portable identifiers.')
            values[key]=value
        elif key in ('seed','segments'):
            require(re.fullmatch(r'\d+',value) is not None,'MODEL3D_PARAMETER',f'{key} must be a whole number.')
            values[key]=int(value)
        else:
            try: number=float(value)
            except ValueError: number=float('nan')
            require(math.isfinite(number),'MODEL3D_PARAMETER',f'{key} must be finite.')
            values[key]=number
    require(seen == _KEYS,'MODEL3D_PARAMETER','Description must include every documented lamp field.')
    require(all(.001<=values[k]<=2 for k in ('base_radius','base_height','arm_length','upper_length','shade_radius','bulb_radius')),'MODEL3D_PARAMETER','Dimensions must be within [0.001, 2] meters.')
    require(values['bulb_radius']<values['shade_radius'],'MODEL3D_PARAMETER','Bulb must fit within the shade.')
    require(-150<=values['elbow_angle_deg']<=150,'MODEL3D_PARAMETER','Elbow angle must be within [-150, 150].')
    require(8<=values['segments']<=64,'MODEL3D_PARAMETER','Tessellation must be within [8, 64].')
    require(values['seed']<=2**31-1,'MODEL3D_PARAMETER','Seed is out of range.')
    return values

def _rotate_y(point,angle):
    c,s=math.cos(angle),math.sin(angle)
    return np.array([c*point[0]+s*point[2],point[1],-s*point[0]+c*point[2]])

def build_lamp(description,output_path=None):
    """Build named meshes and retained editable joints; optionally export GLB."""
    v=_parse(description); names=[v[k] for k in ('base_material','arm_material','shade_material','bulb_material')]
    require(len(set(names))==4,'MODEL3D_PARAMETER','Lamp material names must be distinct.')
    colors=[[.13,.14,.16,1.],[.55,.58,.61,1.],[.78,.74,.65,1.],[1.,.83,.53,1.]]
    materials=[{'name':n,'pbrMetallicRoughness':{'baseColorFactor':c,'metallicFactor':.35 if i<2 else 0.,'roughnessFactor':.42}} for i,(n,c) in enumerate(zip(names,colors))]
    meshes=[]
    def add(kind,name,material,params,center,direction=None):
        src=primitive(kind,params,name=name).mesh; points=src.positions.copy(); attrs={k:a.copy() for k,a in src.attributes.items()}
        phase=(v['seed'] % 2**31)*(2*math.pi/2**31)
        points=np.array([_rotate_y(p,phase) for p in points])
        if 'NORMAL' in attrs: attrs['NORMAL']=np.array([_rotate_y(n,phase) for n in attrs['NORMAL']])
        if direction is not None:
            direction=np.asarray(direction,float); direction/=np.linalg.norm(direction); theta=math.atan2(direction[0],direction[1])
            points=np.array([_rotate_y(p,theta) for p in points])
            if 'NORMAL' in attrs: attrs['NORMAL']=np.array([_rotate_y(n,theta) for n in attrs['NORMAL']])
        points+=center
        meshes.append(Mesh(name,points,src.triangles.copy(),material=material,attributes=attrs,name=name))
    add('cylinder','base',0,{'radius':v['base_radius'],'height':v['base_height'],'segments':v['segments']},np.array([0.,v['base_height']/2,0.]))
    p0=np.array([0.,v['base_height'],0.]); t0=math.radians(-20.); d0=np.array([math.sin(t0),math.cos(t0),0.]); p1=p0+d0*v['arm_length']
    add('cylinder','lower_arm',1,{'radius':.009,'height':v['arm_length'],'segments':v['segments']},(p0+p1)/2,d0)
    t1=t0+math.radians(v['elbow_angle_deg']); d1=np.array([math.sin(t1),math.cos(t1),0.]); p2=p1+d1*v['upper_length']
    add('cylinder','upper_arm',1,{'radius':.008,'height':v['upper_length'],'segments':v['segments']},(p1+p2)/2,d1)
    shade_center=p2+d1*v['shade_radius']*.32
    add('cone','shade',2,{'radius':v['shade_radius'],'height':v['shade_radius']*.8,'segments':v['segments']},shade_center,-d1)
    bulb_center=p2+d1*v['shade_radius']*.67
    add('sphere','bulb',3,{'radius':v['bulb_radius'],'segments':v['segments'],'rings':max(4,v['segments']//2)},bulb_center)
    geometry=Geometry(meshes,materials); validate_geometry(geometry)
    joints=[{'name':'base-pivot','angle_degrees':-20.,'parent':'base','child':'lower_arm','parent_endpoint':p0.tolist(),'child_endpoint':p0.tolist()},
            {'name':'elbow','angle_degrees':v['elbow_angle_deg'],'parent':'lower_arm','child':'upper_arm','parent_endpoint':p1.tolist(),'child_endpoint':p1.tolist()}]
    result={'geometry':geometry,'joints':joints,'seed':v['seed'],'attachments':{
        'local_positions':{'shade':[0.,v['shade_radius']*.32,0.],
                           'bulb':[0.,-v['shade_radius']*.35,0.]},
        'world_positions':{'shade_center':shade_center.tolist(),'bulb_center':bulb_center.tolist()},
        'bulb_center':bulb_center.tolist(),'shade_bulb_axis_point':bulb_center.tolist(),
        'bulb_clearance':v['shade_radius']-v['bulb_radius'],
        'parent':{'upper_arm':'lower_arm','shade':'upper_arm','bulb':'shade'}},
        'dimensions':{k:v[k] for k in ('base_radius','base_height','arm_length','upper_length','shade_radius','bulb_radius')}}
    if output_path is not None:
        from rig_gltf import export_geometry
        target=Path(output_path)
        require(target.suffix.lower()=='.glb','MODEL3D_EXPORT_FORMAT','Lamp output path must end in .glb.')
        require(target.parent.is_dir(),'MODEL3D_EXPORT_PATH','Lamp output parent must already exist.')
        require(not target.exists(),'MODEL3D_EXPORT_EXISTS','Lamp output path already exists.')
        result['export']=export_geometry(geometry,target)
    return result
