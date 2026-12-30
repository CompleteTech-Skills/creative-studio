"""Strict additive Mantaflow liquid settings; no solver is imported here."""
from copy import deepcopy
from fractions import Fraction
import math
import struct

import physics_backends as core


def _native_float(value):
    return struct.unpack('<f',struct.pack('<f',value))[0] or 0.

# Passive effectors have no rigid-body material controls in this profile.
_OBSTACLE_MATERIAL = dict(density=1000, static_friction=.5, dynamic_friction=.5,
    restitution=0, linear_damping=0, angular_damping=0)

DEFAULT_SETTINGS = dict(schema_version=1, kind='hatch-3d-liquid-settings',
    emission_end_frame=12, flow_behavior='INFLOW', initial_velocity=[0.,0.,0.],
    particle_radius=1., mesh_scale=1, collision_distance=1.5,
    cfl=2., minimum_substeps=1, maximum_substeps=4,
    boundaries=dict(front=True,back=True,left=True,right=True,top=True,bottom=True),
    render_frames=[0,23,47], render_size=128, render_samples=8)


def schemas():
    props=dict(schema_version={'const':1},kind={'const':'hatch-3d-liquid-settings'},
        emission_end_frame=dict(type='integer',minimum=1,maximum=63),
        flow_behavior={'enum':['INFLOW','GEOMETRY']},
        initial_velocity=dict(type='array',minItems=3,maxItems=3,items=dict(type='number',minimum=-20,maximum=20)),
        particle_radius=dict(type='number',minimum=.5,maximum=2),
        mesh_scale=dict(type='integer',minimum=1,maximum=2),
        collision_distance=dict(type='number',minimum=.001,maximum=10),
        cfl=dict(type='number',minimum=.1,maximum=10),
        minimum_substeps=dict(type='integer',minimum=1,maximum=16),
        maximum_substeps=dict(type='integer',minimum=1,maximum=16),
        boundaries=dict(type='object',additionalProperties=False,properties={k:{'type':'boolean'} for k in DEFAULT_SETTINGS['boundaries']},required=list(DEFAULT_SETTINGS['boundaries'])),
        render_frames=dict(type='array',minItems=1,maxItems=8,uniqueItems=True,items=dict(type='integer',minimum=0,maximum=63)),
        render_size=dict(type='integer',minimum=64,maximum=256),render_samples=dict(type='integer',minimum=1,maximum=16))
    schema={
        '$schema':'https://json-schema.org/draft/2020-12/schema',
        'title':'Hatch native liquid settings','type':'object','additionalProperties':False,
        'properties':props,'required':list(props),
        'if':{'properties':{'flow_behavior':{'const':'GEOMETRY'}}},
        'then':{'properties':{'emission_end_frame':{'const':1}}},
    }
    return {'physics-liquid-settings.schema.json':schema}


def validate_settings(value, frames):
    value=core.parse(core.canonical(value))
    core.require(type(value) is dict and set(value)==set(DEFAULT_SETTINGS),
        'PHYSICS_LIQUID_SETTINGS','Liquid settings require the exact versioned fields.')
    core.require(type(value['schema_version']) is int and value['schema_version']==1 and value['kind']=='hatch-3d-liquid-settings',
        'PHYSICS_LIQUID_SETTINGS','Unknown liquid settings version.')
    for key,low,high in [('emission_end_frame',1,frames-1),('mesh_scale',1,2),('minimum_substeps',1,16),
        ('maximum_substeps',1,16),('render_size',64,256),('render_samples',1,16)]:
        core.require(type(value[key]) is int and low<=value[key]<=high,'PHYSICS_LIQUID_SETTINGS','Invalid integer setting: '+key)
    for key,low,high in [('particle_radius',.5,2),('collision_distance',.001,10),('cfl',.1,10)]:
        core.require(type(value[key]) in (int,float) and math.isfinite(value[key]) and low<=value[key]<=high,
            'PHYSICS_LIQUID_SETTINGS','Invalid scalar setting: '+key)
    v=value['initial_velocity']
    core.require(type(v) is list and len(v)==3 and all(type(x) in (int,float) and math.isfinite(x) and abs(x)<=20 for x in v),
        'PHYSICS_LIQUID_SETTINGS','Invalid initial velocity.')
    core.require(value['flow_behavior'] in ('INFLOW','GEOMETRY') and value['minimum_substeps']<=value['maximum_substeps'],
        'PHYSICS_LIQUID_SETTINGS','Unsupported flow or adaptive-step policy.')
    core.require(value['flow_behavior']!='GEOMETRY' or value['emission_end_frame']==1,
        'PHYSICS_LIQUID_SETTINGS','GEOMETRY seeds only the initial frame and requires emission_end_frame to be 1.')
    b=value['boundaries']
    core.require(type(b) is dict and set(b)==set(DEFAULT_SETTINGS['boundaries']) and all(type(x) is bool for x in b.values()),
        'PHYSICS_LIQUID_SETTINGS','Every domain boundary requires an explicit boolean.')
    r=value['render_frames']
    core.require(type(r) is list and 1<=len(r)<=8 and all(type(x) is int and 0<=x<frames for x in r) and len(set(r))==len(r),
        'PHYSICS_LIQUID_SETTINGS','Invalid render frame selection.')
    return value


def admit(world, settings):
    world=core._world(world)
    frames=world['frame_range']['end']
    solver,budgets=world['solver'],world['budgets']
    core.require(solver['backend']=='blender' and solver['adapter_version']==core.ADAPTER_VERSION and
        solver['reproducibility'] in ('not-guaranteed','verified-cache-replay'),
        'PHYSICS_LIQUID_UNSUPPORTED','Liquid jobs require Blender adapter 1.0.0 and non-pinned reproducibility.')
    core.require(world['frame_range']['start']==0 and 2<=frames<=64 and
        set(solver['required_categories'])=={'rigid-body','liquid'},
        'PHYSICS_LIQUID_UNSUPPORTED','Liquid jobs require 2..64 zero-origin frames and explicit static/kinematic body plus liquid categories.')
    fps=core._ratio(world['fps'])
    core.require(1<=fps<=240 and world['fps']['numerator']<=32767,
        'PHYSICS_LIQUID_UNSUPPORTED','Liquid frame rate must be 1..240 fps with numerator <=32767.')
    core.require(len(world['components'])==1 and world['components'][0]['category']=='liquid' and not world['joints'] and not world['events'] and not world['forces'],
        'PHYSICS_LIQUID_UNSUPPORTED','This adapter supports one liquid domain without rigid joints/events/force fields.')
    d=world['components'][0]
    d['resolution']=[int(x) for x in d['resolution']]
    d['max_secondary_particles']=int(d['max_secondary_particles'])
    core.require(len(d['id'].encode())<=63 and d['transform']['rotation']==[0,0,0,1] and len(set(d['size']))==1 and len(set(d['resolution']))==1 and
        8<=d['resolution'][0]<=64 and .1<=d['size'][0]<=100 and all(abs(x)<=1000 for x in d['transform']['translation']),
        'PHYSICS_LIQUID_UNSUPPORTED','Liquid domain must be an unrotated cube with <=63-byte id and bounded 8..64 resolution.')
    core.require(not d['combustion'] and d['max_secondary_particles']==0 and d['density']==1000 and d['temperature']==293.15 and 0<=d['viscosity']<=1,
        'PHYSICS_LIQUID_UNSUPPORTED','Only normalized incompressible water density, explicit viscosity and no secondary particles are supported.')
    core.require(d['viscosity']==0 or _native_float(d['viscosity'])>0,
        'PHYSICS_LIQUID_UNSUPPORTED','Positive viscosity must remain nonzero at native float32 precision.')
    core.require(Fraction(**solver['fixed_step'])==Fraction(world['fps']['denominator'],world['fps']['numerator']) and
        solver['substeps']==1 and solver['iterations']==1 and 'stability' not in solver,
        'PHYSICS_LIQUID_UNSUPPORTED','Liquid timing uses the output interval and separately recorded adaptive CFL settings.')
    core.require(max(map(abs,world['gravity']))<=1000,'PHYSICS_LIQUID_SETTINGS','Gravity exceeds documented native bound.')
    ids={b['id'] for b in world['bodies']};roles=d['emitters']+d['colliders']
    core.require(1<=len(ids)<=16 and d['id'] not in ids and set(roles)==ids and len(roles)==len(set(roles)),
        'PHYSICS_LIQUID_UNSUPPORTED','Each native source body needs a unique role and domain id must be distinct.')
    settings=validate_settings(settings,frames)
    # The native cache bakes frames 1 through frames, including the first frame.
    core.require(frames*settings['maximum_substeps']<=budgets['steps'],
        'PHYSICS_RESOURCE_LIMIT','Liquid adaptive substeps exceed the step budget.')
    cells=d['resolution'][0]**3
    core.require(budgets['memory_bytes']>=512*1024**2 and budgets['cpu_workers']>=1 and
        budgets['cache_bytes']<=core.MAX_CACHE_BYTES and budgets['temporary_bytes']<=core.MAX_CACHE_BYTES and
        budgets['bodies']>=len(world['bodies']) and budgets['colliders']>=len(world['bodies']) and
        budgets['volume_cells']>=cells and budgets['liquid_cells']>=cells and budgets['output_frames']>=frames,
        'PHYSICS_RESOURCE_LIMIT','Liquid world budgets are below job demand or exceed 256MiB cache/temp limit.')
    materials={m['id']:m for m in world['materials']}
    for b in world['bodies']:
        core.require(len(b['id'].encode())<=63 and b['mode'] in ('static','kinematic') and b['parent'] is None and
            b['linear_velocity']==[0,0,0] and b['angular_velocity']==[0,0,0] and
            max(map(abs,b['transform']['translation']))<=10000 and
            (b['mode']!='kinematic' or b['id'] in d['colliders']),
            'PHYSICS_LIQUID_UNSUPPORTED','Only bounded static sources and authored kinematic obstacles with <=63-byte ids are supported.')
        core.require(len(b['colliders'])==1 and b['colliders'][0]['shape']['type'] in ('sphere','box'),
            'PHYSICS_LIQUID_UNSUPPORTED','Liquid source admission currently supports actual sphere/box meshes.')
        c=b['colliders'][0]
        if b['id'] in d['colliders']:
            material=materials[c['material']]
            core.require(material['collision_margin']==0,'PHYSICS_MARGIN_UNSUPPORTED',
                'Liquid obstacles require zero collision margin. Only the shared collision_distance is supported.',
                category='capability-gap')
            for field,required in _OBSTACLE_MATERIAL.items():
                core.require(material[field]==required,'PHYSICS_MATERIAL_UNSUPPORTED',
                    f'Liquid obstacles require {field} to be {required}.',category='capability-gap')
        dims=c['shape'].get('size',[c['shape'].get('radius',0)])
        core.require(all(.001<=x<=1000 for x in dims),'PHYSICS_LIQUID_SETTINGS','Liquid source dimensions must be .001..1000 meters.')
        core.require(c['transform']==dict(translation=[0,0,0],rotation=[0,0,0,1]) and not c['sensor'] and c['group']==1 and c['mask']==2**32-1,
            'PHYSICS_LIQUID_UNSUPPORTED','Liquid sources require identity nonsensor unfiltered collider transforms.')
    return world,settings
