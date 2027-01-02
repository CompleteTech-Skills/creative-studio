"""Procedural Scene3D recipes with immutable snapshots and explicit regeneration conflicts.

Meshes remain editable scene nodes, and hash-bound recipes are separate resources.
There is no implicit renderer, material translator, cave generator or AI dependency.
"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

from asset_library import read_source_bytes
from scene3d_contracts import COORDINATES, ID, MAX_DOCUMENT_BYTES, canonical_bytes, load_project, validate_document
from rig_errors import RigError, decode_json
from scene3d_example import node, build_example
from scene3d_geometry import primitive, wall, count, positive
from scene3d_graph import SceneGraph, require, _inventories
from scene3d_snapshot import snapshot_project
from scene3d_terrain import Heightfield, scatter
from scene3d_materials import obj_material_bindings


_OMITTED = object()
_RECIPE_FIELDS = {'id','version','seed','generator','parameters','budget'}


def encode(value):
    if isinstance(value, dict) and str(value.get('kind', '')).startswith('scene3d-'):
        return canonical_bytes(value)
    return (json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n').encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def fingerprint(value):
    value=deepcopy(value)
    value['metadata'].pop('generated_fingerprint',None)
    return digest(value)


_MAX_WALL_OPENINGS = 32
_MAX_WALL_SOLID_CELLS = 1024
_MAX_AGGREGATE_TRIANGLES = 200000


def _validate_wall_openings(wall_id, span, height, thickness, openings, *, require_passage=False):
    """Validate one wall's openings and count tessellated solid cells before meshing."""
    code = 'SCENE3D_LAYOUT'
    require(isinstance(openings, (list, tuple)) and len(openings) <= _MAX_WALL_OPENINGS,
            f'Wall {wall_id} supports at most {_MAX_WALL_OPENINGS} openings.', code)
    rectangles = []
    validated = []
    for opening in openings:
        require(isinstance(opening, dict) and set(opening) == {'x', 'y', 'width', 'height'},
                f'Wall {wall_id} opening needs x/y/width/height.', code)
        x, y = opening['x'], opening['y']
        ow, oh = opening['width'], opening['height']
        require(type(x) in (int, float) and type(y) in (int, float)
                and math.isfinite(x) and math.isfinite(y)
                and 0 <= x <= span and 0 <= y <= height,
                f'Wall {wall_id} opening origin lies outside wall.', code)
        require(type(ow) in (int, float) and type(oh) in (int, float)
                and math.isfinite(ow) and math.isfinite(oh)
                and 0 < ow <= 10000 and 0 < oh <= 10000,
                f'Wall {wall_id} opening dimensions must be finite and positive.', code)
        ow = float(ow)
        oh = float(oh)
        require(x + ow <= span and y + oh <= height,
                f'Wall {wall_id} opening lies outside wall.', code)
        rectangles.append((float(x), float(y), float(x) + ow, float(y) + oh))
        validated.append(dict(x=float(x), y=float(y), width=ow, height=oh))
    for i, (ax0, ay0, ax1, ay1) in enumerate(rectangles):
        for bx0, by0, bx1, by1 in rectangles[i + 1:]:
            require(not (max(ax0, bx0) < min(ax1, bx1) and max(ay0, by0) < min(ay1, by1)),
                    f'Wall {wall_id} openings overlap.', code)
    if require_passage:
        half_t = thickness / 2
        has_passage = any(
            ay0 == 0.0 and ax0 >= half_t and ax1 <= span - half_t
            for ax0, ay0, ax1, _ in rectangles
        )
        require(has_passage,
                f'Internal partition {wall_id} requires a floor-level opening clear of outer walls.', code)
    xs = sorted({0.0, span, *[v for r in rectangles for v in (r[0], r[2])]})
    ys = sorted({0.0, height, *[v for r in rectangles for v in (r[1], r[3])]})
    solid_cells = 0
    for x0, x1 in zip(xs, xs[1:]):
        mx = (x0 + x1) / 2
        for y0, y1 in zip(ys, ys[1:]):
            my = (y0 + y1) / 2
            if not any(a <= mx <= c and b <= my <= d for a, b, c, d in rectangles):
                solid_cells += 1
    require(solid_cells > 0, f'Openings remove the whole wall {wall_id}.', code)
    require(solid_cells <= _MAX_WALL_SOLID_CELLS,
            f'Wall {wall_id} tessellation exceeds {_MAX_WALL_SOLID_CELLS} solid cells.', code)
    return validated, solid_cells


def _room_wall_openings(parameters, kind, rooms, w, d, h, t, dw, dh, budget):
    """Resolve and validate all room wall openings and pre-check budgets before meshing."""
    code = 'SCENE3D_LAYOUT'
    outer_ids = {f'outer-{i}-{side}': (i, side) for i in range(rooms) for side in (-1, 1)}
    partition_ids = {f'partition-{i}': i for i in range(rooms + 1)}
    valid_ids = set(outer_ids) | set(partition_ids)

    overrides = parameters.get('wall_openings')
    if overrides is None:
        require('wall_openings' not in parameters, 'wall_openings must be an object.', code)
        overrides = {}
    else:
        require(isinstance(overrides, dict), 'wall_openings must be an object.', code)
        unknown = set(overrides) - valid_ids
        require(not unknown, 'Unknown wall identifier: ' + ', '.join(sorted(map(str, unknown))), code)

    if 'windows' in parameters and parameters['windows'] is False:
        require(not any(overrides.get(wall_id) for wall_id in outer_ids),
                'windows=false conflicts with non-empty outer wall openings.', code)
    if 'external_door' in parameters and 'partition-0' in overrides:
        if parameters['external_door'] is False and len(overrides['partition-0']) > 0:
            require(False, 'external_door=false conflicts with partition-0 openings.', code)
        if parameters['external_door'] is True and len(overrides['partition-0']) == 0:
            require(False, 'external_door=true conflicts with empty partition-0 openings.', code)

    node_count = rooms * 4 + (rooms + 1)
    non_wall_triangles = rooms * 24  # floor (12) + ceiling (12)
    if kind == 'fantasy':
        node_count += rooms * 2
        non_wall_triangles += rooms * 2 * 48  # two 12-segment cylinders
    if kind == 'science-fiction':
        node_count += rooms
        non_wall_triangles += rooms * 12  # one beam box
    require(node_count <= budget, 'Generator node budget exceeded.', code)

    default_windows = [dict(x=w * .35, y=h * .5, width=w * .3, height=h * .25)] if parameters.get('windows', True) else []
    default_door = [dict(x=(d - dw) / 2, y=0, width=dw, height=dh)]
    total_solid_cells = 0
    outer_openings = {}
    partition_openings = {}

    for wall_id in outer_ids:
        raw = overrides[wall_id] if wall_id in overrides else default_windows
        validated, cells = _validate_wall_openings(wall_id, w, h, t, raw, require_passage=False)
        outer_openings[wall_id] = validated
        total_solid_cells += cells

    for wall_id, index in partition_ids.items():
        if wall_id in overrides:
            raw = overrides[wall_id]
        elif 0 < index < rooms or (index == 0 and parameters.get('external_door', False)):
            raw = default_door
        else:
            raw = []
        validated, cells = _validate_wall_openings(wall_id, d, h, t, raw, require_passage=0 < index < rooms)
        partition_openings[wall_id] = validated
        total_solid_cells += cells

    require(non_wall_triangles + total_solid_cells * 12 <= _MAX_AGGREGATE_TRIANGLES,
            'Aggregate triangle budget exceeded.', code)
    return outer_openings, partition_openings


def plan(recipe):
    """Validate a complete recipe and compute actual geometry before touching a scene."""
    require(isinstance(recipe,dict) and set(recipe)==_RECIPE_FIELDS,'Invalid recipe fields.')
    identifier=recipe['id']
    require(isinstance(identifier,str) and identifier.isascii() and identifier.replace('-','').isalnum() and len(identifier)<=48,'Invalid recipe ID.')
    require(recipe['version']==1 and type(recipe['version']) is int,'Unsupported generator version.')
    require(type(recipe['seed']) is int and 0<=recipe['seed']<2**32,'Invalid generator seed.')
    count(recipe['budget'],'node budget',1,1000)
    p=recipe['parameters'];require(isinstance(p,dict),'Parameters must be an object.')
    objects=[]
    def add(label,mesh,position=(0,0,0),rotation=None):
        require(len(objects)<recipe['budget'],'Generator node budget exceeded.','SCENE3D_LAYOUT')
        mesh.validate();objects.append(dict(id=identifier+'-'+label,mesh=mesh,position=list(position),rotation=rotation))
    kind=recipe['generator'];require(isinstance(kind,str),'Generator must be text.')
    if kind=='template':
        from scene3d_catalog import template_objects
        objects=template_objects(recipe,plan)
    elif kind=='primitive':
        require(set(p)=={'kind','dimensions'} and isinstance(p['kind'],str) and isinstance(p['dimensions'],dict),
                'Primitive requires a text kind and dimensions object.')
        add('mesh',primitive(p['kind'],**p['dimensions']))
    elif kind=='terrain':
        allowed={'width','depth','resolution','elevation','max_slope','heights','smooth','paths','scatter_count','spacing','scatter_slope','exclusions','mask','mask_target','elevation_edits','lod_strides','planar_uv','scatter_primitive'}
        require(not set(p)-allowed,'Unknown terrain parameter.')
        planar_uv=p.get('planar_uv',False)
        require(type(planar_uv) is bool,'Terrain planar_uv must be boolean.')
        terrain=Heightfield(seed=recipe['seed'],**{k:v for k,v in p.items() if k in {'width','depth','resolution','elevation','max_slope','heights'}})
        if p.get('smooth',0):terrain.smooth(p['smooth'])
        if 'elevation_edits' in p:terrain.edit(p['elevation_edits'])
        if 'mask' in p:terrain.mask(p['mask'],target=p.get('mask_target',0))
        paths=p.get('paths',[])
        require(isinstance(paths,list) and len(paths)<=8,'Terrain supports at most eight paths.')
        require(all(isinstance(path,dict) and isinstance(path.get('points'),list) for path in paths)
                and sum(len(path['points']) for path in paths)<=64,'Path vertex budget exceeded.')
        for path in paths:
            require(isinstance(path,dict) and set(path)=={'points','width','elevation'},'Invalid terrain path.')
            terrain.path(**path)
        add('ground',terrain.mesh(planar_uv=planar_uv))
        strides=p.get('lod_strides',[])
        require(isinstance(strides,list) and len(strides)<=4 and all(type(v) is int for v in strides) and len(set(strides))==len(strides),'Terrain supports up to four distinct integer LOD strides.')
        objects[-1]['lods']=[terrain.lod_mesh(stride,planar_uv=planar_uv) for stride in strides]
        total=count(p.get('scatter_count',0),'scatter count',0,10000)
        custom='scatter_primitive' in p
        if custom:
            prop=p['scatter_primitive']
            require(isinstance(prop,dict) and set(prop)=={'kind','dimensions'} and isinstance(prop['kind'],str)
                    and isinstance(prop['dimensions'],dict),'Scatter primitive needs a text kind and dimensions object.')
            prop_mesh=primitive(prop['kind'],**prop['dimensions'])
            prop_mesh.validate()
            # Bound the full local XZ rectangle by its farthest corner, so the
            # scalar terrain sampler clearance conservatively covers any shape.
            bounds=prop_mesh.bounds
            lo,hi=bounds['minimum'],bounds['maximum']
            clearance=math.hypot(max(abs(lo[0]),abs(hi[0])),max(abs(lo[2]),abs(hi[2])))
            prop_meshes=[prop_mesh]
        else:
            # Keep the historical two-mesh tree and its exact placement contract.
            prop_meshes=[primitive('cylinder',radius=.12,height=1.2,segments=8),
                         primitive('cone',radius=.65,height=1.6,segments=8)]
            clearance=.65
        nodes_per_prop=len(prop_meshes)
        require(len(objects)+total*nodes_per_prop<=recipe['budget'],
                'Generator node budget exceeded.','SCENE3D_LAYOUT')
        base_triangles=sum(len(mesh.triangles) for o in objects for mesh in [o['mesh'],*o.get('lods',[])])
        prop_triangles=sum(len(mesh.triangles) for mesh in prop_meshes)
        require(base_triangles+total*prop_triangles<=200000,'Aggregate triangle budget exceeded.')
        positions=[] if total==0 else scatter(terrain,total,spacing=p.get('spacing',1.3),seed=recipe['seed'],clearance=clearance,
                        max_slope=p.get('scatter_slope',30),exclusions=p.get('exclusions',()),footprint=custom)
        for i,position in enumerate(positions):
            if custom:
                mesh=prop_meshes[0]
                add(f'prop-{i}',mesh,[position[0],position[1]-mesh.bounds['minimum'][1],position[2]])
            else:
                # The historical trunk/crown positions remain byte-for-byte stable.
                add(f'trunk-{i}',prop_meshes[0],[position[0],position[1]+.6,position[2]])
                add(f'crown-{i}',prop_meshes[1],[position[0],position[1]+1.8,position[2]])
    elif kind in ('rooms','workshop','fantasy','science-fiction'):
        require(not set(p)-{'rooms','width','depth','height','thickness','door_width','door_height','windows','external_door','wall_openings'},'Unknown architecture parameter.')
        rooms=count(p.get('rooms',2),'rooms',1,20)
        w,d,h,t=[positive(p.get(k,v),k) for k,v in [('width',5),('depth',5),('height',3),('thickness',.2)]]
        dw=positive(p.get('door_width',1.2),'door width');dh=positive(p.get('door_height',2.2),'door height')
        require(dw<w-2*t and (rooms==1 and not p.get('external_door',False) or dw<d-2*t) and dh<h and t<min(w,d)/4,'Impossible room opening or wall thickness.','SCENE3D_LAYOUT')
        require(type(p.get('windows',True)) is bool,'Windows must be boolean.')
        require(type(p.get('external_door',False)) is bool,'External door must be boolean.')
        # Shared walls are emitted once; doorway continuity is structural, not approximate adjacency.
        outer_openings,partition_openings=_room_wall_openings(p,kind,rooms,w,d,h,t,dw,dh,recipe['budget'])
        for i in range(rooms):
            x=i*w
            add(f'floor-{i}',primitive('box',width=w,height=t,depth=d),[x,-t/2,0])
            add(f'ceiling-{i}',primitive('box',width=w,height=t,depth=d),[x,h+t/2,0])
            for side in (-1,1):add(f'outer-{i}-{side}',wall(w,h,t,outer_openings[f'outer-{i}-{side}']),[x,0,side*d/2])
            if kind=='fantasy':
                for side in (-1,1):add(f'tower-{i}-{side}',primitive('cylinder',radius=.6,height=h+1,segments=12),[x-w/2,(h+1)/2,side*d/2])
            if kind=='science-fiction':
                add(f'beam-{i}',primitive('beam',width=.2,height=h,depth=.25),[x,h/2,0])
        # Along X, these walls are rotated to occupy the YZ plane.
        q=[0,2**-.5,0,2**-.5]
        for i in range(rooms+1):
            add(f'partition-{i}',wall(d,h,t,partition_openings[f'partition-{i}']),[(i-.5)*w,0,0],q)
    else:
        require(False,'Unsupported generator; heightfields do not model caves or overhangs.','SCENE3D_GENERATOR')
    require(sum(len(mesh.triangles) for o in objects for mesh in [o['mesh'],*o.get('lods',[])])<=200000,'Aggregate triangle budget exceeded.')
    return objects


def _mesh_resource(mesh,bundle,documents,payloads,*,lods=()):
    """One shared publisher for base and LOD meshes, with identity-bound LOD closure."""
    mesh.validate();raw=mesh.obj();sha=hashlib.sha256(raw).hexdigest();path='generated/mesh-'+sha+'.obj'
    payloads[path]=raw;file=dict(path=path,sha256=sha)
    identity=sha if not lods else hashlib.sha256((sha+json.dumps(lods,sort_keys=True,separators=(',',':'))).encode()).hexdigest()
    # A mapping upgrade is a new immutable asset identity, even when OBJ bytes match.
    identity=hashlib.sha256(('obj-surface-v1\0'+identity).encode()).hexdigest()
    identifier='mesh-'+identity[:32]
    asset=dict(schema_version=1,kind='scene3d-asset',id=identifier,version='1.0.0',name=identifier,
        asset_type='mesh',content=file,source=file,provenance=dict(origin='authored',fixture=False,tool='scene3d-generator-v1',
        inputs=[],attribution='Procedural scene geometry',license='CC0-1.0'),coordinate_system=COORDINATES,
        original_coordinate_system='right-handed Y-up meters',pivot=[0,0,0],meshes=[file],materials=[],bounds=mesh.bounds,
        collision=None,sockets=[],components={},skeleton=None,animations=[],lods=list(lods),dependencies=list(lods),
        material_bindings=obj_material_bindings(identifier),
        resources=dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles),bytes=len(raw)),validation=[],review=dict(status='unreviewed',receipts=[]))
    validate_document(asset,'asset');asset_path='generated/'+identifier+'.json'
    reference=dict(path=asset_path,sha256=digest(asset),id=identifier,version='1.0.0',kind='scene3d-asset')
    if asset_path not in bundle['documents']:documents[asset_path]=asset
    else:require(bundle['documents'][asset_path]==asset,'Generated asset identity collision.')
    return reference


def _generator_history(scene,key):
    raw=scene['metadata'].get(key,'[]')
    require(isinstance(raw,str) and len(raw)<=4096,'Generator history must be bounded JSON text.','SCENE3D_GENERATOR_HISTORY')
    try:
        entries=decode_json(raw)
    except RigError as exc:
        raise RigError('SCENE3D_GENERATOR_HISTORY','Invalid generator history: '+str(exc),stage='scene3d-generator') from exc
    require(isinstance(entries,list) and len(entries)<=1000 and
            all(isinstance(i,str) and 1<=len(i)<=128 for i in entries) and len(entries)==len(set(entries)),
            'Generator history must contain distinct bounded node IDs.','SCENE3D_GENERATOR_HISTORY')
    return entries


def _placement(offset,parent,code='SCENE3D_EDIT'):
    offset=[0,0,0] if offset is None else offset
    require(isinstance(offset,(list,tuple)) and len(offset)==3 and
            all(type(x) in (int,float) and abs(x)<=1000000 and math.isfinite(x) for x in offset),
            'Offset must be a bounded finite vector.',code)
    require(parent is None or isinstance(parent,str) and re.fullmatch(ID['pattern'],parent),
            'Parent must be a node ID or null.',code)
    return list(offset),parent


def _stored_placement(source,bundle,scene,rid):
    key='generator_recipe_'+rid
    if key not in scene['metadata']:
        return [0,0,0],None
    code='SCENE3D_GENERATOR_HISTORY'
    path=scene['metadata'][key]
    require(isinstance(path,str) and re.fullmatch(r'generated/recipe-[0-9a-f]{64}\.json',path),
            'Generator recipe metadata must name a generated recipe.',code)
    reference=next((r for r in scene['recipes'] if r['path']==path),None)
    require(reference is not None and path=='generated/recipe-'+reference['sha256']+'.json',
            'Generator recipe metadata must select a hash-bound scene recipe.',code)
    record=bundle['inventory'][path]
    require(0<record['bytes']<=MAX_DOCUMENT_BYTES,'Stored generator recipe exceeds its byte budget.',code)
    try:
        raw=read_source_bytes(source/path,record['bytes'])
        require(len(raw)==record['bytes'] and hashlib.sha256(raw).hexdigest()==reference['sha256'],
                'Stored generator recipe changed after validation.',code)
        stored=decode_json(raw,max_bytes=MAX_DOCUMENT_BYTES)
    except RigError as exc:
        raise RigError(code,'Cannot read stored generator recipe: '+str(exc),stage='scene3d-generator') from exc
    require(isinstance(stored,dict),'Stored generator recipe must be an object.',code)
    recipe=stored
    offset,parent=[0,0,0],None
    if set(stored)=={'recipe','placement'}:
        recipe=stored['recipe'];placement=stored['placement']
        require(isinstance(placement,dict) and set(placement)=={'offset','parent'} and
                isinstance(placement['offset'],list),'Invalid stored generator placement.',code)
        offset,parent=_placement(placement['offset'],placement['parent'],code)
    require(isinstance(recipe,dict) and set(recipe)==_RECIPE_FIELDS and recipe['id']==rid and
            type(recipe['version']) is int and recipe['version']==1,'Invalid stored generator recipe identity.',code)
    return offset,parent


def _prepare_recipe(source,bundle,scene,recipe,*,policy='preserve',offset=_OMITTED,parent=_OMITTED):
    """Prepare one recipe entirely in memory; publication is owned by apply_recipes."""
    require(policy in ('preserve','reject'),'Regeneration policy must be preserve or reject.')
    require(scene['kind']=='scene3d-scene','Select a scene manifest.')
    rid=recipe['id']
    require(re.fullmatch(ID['pattern'],rid) and re.fullmatch(ID['pattern'],'generator_deleted_'+rid),
            'Recipe ID must fit Scene3D node IDs and generator metadata keys.','SCENE3D_GENERATOR_ID')
    objects=plan(recipe)
    require(all(re.fullmatch(ID['pattern'],item['id']) for item in objects),
            'Generated node IDs must fit the Scene3D ID format.','SCENE3D_GENERATOR_ID')
    scene=deepcopy(scene)
    if offset is _OMITTED or parent is _OMITTED:
        stored_offset,stored_parent=_stored_placement(source,bundle,scene,rid)
        offset=stored_offset if offset is _OMITTED else offset
        parent=stored_parent if parent is _OMITTED else parent
    offset,parent=_placement(offset,parent)
    old={n['id']:n for n in scene['nodes'] if n['metadata'].get('generator_id')==rid}
    previous=_generator_history(scene,'generator_nodes_'+rid)
    modified={i for i,n in old.items() if fingerprint(n)!=n['metadata'].get('generated_fingerprint')}
    tombstones=_generator_history(scene,'generator_deleted_'+rid)
    deleted=(set(previous)|set(tombstones))-set(old)
    conflicts=sorted(modified|deleted)
    require(policy!='reject' or not conflicts,'Generated nodes contain manual overrides: '+', '.join(conflicts),'SCENE3D_GENERATOR_CONFLICT')
    scene['nodes']=[n for n in scene['nodes'] if n['id'] not in old or n['id'] in modified]
    retained={n['id'] for n in scene['nodes']};payloads={};documents={};refs=[]
    for item in objects:
        identifier=item['id']
        if identifier in modified or identifier in deleted:continue
        require(identifier not in retained,'Generated node ID collides with authored node.','SCENE3D_GENERATOR_CONFLICT')
        mesh=item['mesh']
        lods=[_mesh_resource(lod,bundle,documents,payloads) for lod in item.get('lods',[])]
        reference=_mesh_resource(mesh,bundle,documents,payloads,lods=lods)
        refs.append(reference)
        n=node(identifier,'mesh_instance',parent);n['asset']=reference
        n['transform']['translation']=[a+b for a,b in zip(item['position'],offset)]
        if item['rotation'] is not None:n['transform']['rotation']=item['rotation']
        n['bounds']=mesh.bounds;n['metadata']={'generator_id':rid,'generator_version':1}
        n['metadata']['generated_fingerprint']=fingerprint(n);scene['nodes'].append(n)
    persisted=deepcopy(recipe) if offset==[0,0,0] and parent is None else dict(recipe=recipe,placement=dict(offset=list(offset),parent=parent))
    recipe_raw=encode(persisted)
    require(len(recipe_raw)<=MAX_DOCUMENT_BYTES,'Generator recipe exceeds its byte budget.')
    recipe_sha=hashlib.sha256(recipe_raw).hexdigest()
    recipe_path='generated/recipe-'+recipe_sha+'.json';payloads[recipe_path]=recipe_raw
    old_recipe=scene['metadata'].get('generator_recipe_'+rid)
    scene['recipes']=[r for r in scene['recipes'] if r['path']!=old_recipe]+[dict(path=recipe_path,sha256=recipe_sha)]
    scene['metadata']['generator_recipe_'+rid]=recipe_path
    scene['metadata']['generator_deleted_'+rid]=json.dumps(sorted(deleted),separators=(',',':'))
    require(len(scene['metadata']['generator_deleted_'+rid])<=4096,'Generator deletion history exceeds metadata budget.')
    planned=[o['id'] for o in objects]
    # A preserved edit remains generator-owned even if the new recipe omits it.
    tracked=planned+sorted(modified-set(planned))
    scene['metadata']['generator_nodes_'+rid]=json.dumps(tracked,separators=(',',':'))
    require(len(tracked)<=1000 and len(scene['metadata']['generator_nodes_'+rid])<=4096,
            'Generator history exceeds metadata budget.')
    existing={(r['id'],r['version']):r for r in scene['dependencies']}
    for ref in refs:existing[(ref['id'],ref['version'])]=ref
    scene['dependencies']=list(existing.values());_inventories(scene)
    return dict(scene=scene,documents=documents,payloads=payloads,conflicts=conflicts,
                generated=len(objects)-len(set(o['id'] for o in objects)&(modified|deleted)),
                triangles=sum(len(mesh.triangles) for o in objects for mesh in [o['mesh'],*o.get('lods',[])]))


def apply_recipes(source,destination,scene_path,recipes,*,policy='preserve',offsets=None,parents=None):
    """Prepare up to 16 named recipes, validate together, and publish one snapshot.

    Offsets are local translations and parents are exact node IDs. Both are
    stored beside each recipe. Omitted map entries keep the stored value. A
    None entry resets the offset to the origin or the parent to the scene root.
    A failure in any recipe leaves the source and destination unchanged.
    """
    require(isinstance(recipes,(list,tuple)) and 1<=len(recipes)<=16,'A batch contains one to sixteen recipes.')
    require(all(isinstance(r,dict) and isinstance(r.get('id'),str) for r in recipes),'Recipes need text IDs.')
    ids=[r['id'] for r in recipes];require(len(set(ids))==len(ids),'Duplicate recipe IDs in one batch.')
    offsets={} if offsets is None else offsets;parents={} if parents is None else parents
    require(isinstance(offsets,dict) and isinstance(parents,dict) and not (set(offsets)|set(parents))-set(ids),'Placement maps must select batch recipe IDs.')
    source=Path(source).resolve(strict=True)
    bundle=load_project(source)
    require(scene_path in bundle['documents'],'Unknown selected scene.')
    scene=deepcopy(bundle['documents'][scene_path]);documents={};payloads={};conflicts=[];generated=0;triangles=0
    context=dict(bundle);context['documents']=dict(bundle['documents'])
    for recipe in recipes:
        prepared=_prepare_recipe(source,context,scene,recipe,policy=policy,
                                 offset=offsets.get(recipe['id'],_OMITTED),parent=parents.get(recipe['id'],_OMITTED))
        scene=prepared['scene'];generated+=prepared['generated'];triangles+=prepared['triangles']
        require(len(scene['nodes'])<=10000 and triangles<=200000,'Aggregate generator batch budget exceeded.')
        for path,raw in prepared['payloads'].items():
            require(path not in payloads or payloads[path]==raw,'Generated payload collision.')
            payloads[path]=raw
        documents.update(prepared['documents']);context['documents'].update(prepared['documents']);conflicts+=prepared['conflicts']
    scene['revision']+=1
    graph=SceneGraph(scene)
    result=snapshot_project(source,destination,graph,scene_path=scene_path,derived_documents=documents,
                            extra_payloads=payloads,expected_project_sha256=bundle['inventory']['project.json']['sha256'])
    return dict(snapshot=result,conflicts=sorted(set(conflicts)),generated=generated)


def apply_recipe(source,destination,scene_path,recipe,*,policy='preserve',offset=_OMITTED,parent=_OMITTED):
    """Publish one recipe with the same placement and conflict rules as apply_recipes."""
    identifier=recipe.get('id') if isinstance(recipe,dict) else None
    return apply_recipes(source,destination,scene_path,[recipe],policy=policy,
                         offsets=None if offset is _OMITTED else {identifier:offset},
                         parents=None if parent is _OMITTED else {identifier:parent})


def create_environments(destination,recipes,*,offsets=None,parents=None):
    """Create a first project from an atomic batch through the existing snapshot owner."""
    destination=Path(destination).absolute()
    with tempfile.TemporaryDirectory(prefix='scene3d-generator-') as temp:
        source=Path(temp)/'source';build_example(source)
        project=json.loads((source/'project.json').read_text())
        project['budgets'].update(max_nodes=10000,max_files=4096,max_bytes=256*1024*1024)
        (source/'project.json').write_bytes(canonical_bytes(project))
        return apply_recipes(source,destination,'example-scene.json',recipes,offsets=offsets,parents=parents)


def create_environment(destination,recipe):
    """Create a first editable project containing one generated environment."""
    return create_environments(destination,[recipe])


def load_meshes(root, scene_path):
    """Read verified generator meshes keyed by node ID, in node-local coordinates.

    General imported assets remain owned by the import/evaluation adapter. This
    adapter accepts only the exact bounded triangular OBJ grammar emitted here.
    """
    from scene3d_geometry import Mesh
    root=Path(root);bundle=load_project(root)
    scene=bundle['documents'][scene_path];require(scene['kind']=='scene3d-scene','Select a scene.')
    result={}
    for n in scene['nodes']:
        if 'generator_id' not in n['metadata'] or 'asset' not in n:continue
        asset=bundle['documents'][n['asset']['path']]
        require(asset['provenance']['tool']=='scene3d-generator-v1','Generated node uses a foreign geometry owner.')
        content=asset['content'];record=bundle['inventory'][content['path']]
        raw=read_source_bytes(root/content['path'],record['bytes'])
        require(len(raw)==record['bytes'] and hashlib.sha256(raw).hexdigest()==content['sha256'],'Geometry changed after validation.')
        vertices=[];triangles=[]
        try:
            for line in raw.decode('ascii').splitlines():
                parts=line.split()
                if not parts or parts[0]=='#':continue
                if parts[0]=='v':
                    require(len(parts)==4,'Malformed generated vertex.')
                    vertices.append([float(x) for x in parts[1:]])
                elif parts[0]=='f':
                    require(len(parts)==4,'Generated mesh must be triangular.')
                    triangles.append([int(x.split('/')[0])-1 for x in parts[1:]])
                else:require(parts[0] in ('vn','vt'),'Unexpected generated OBJ record.')
            mesh=Mesh(vertices,triangles).validate()
        except (ValueError,UnicodeError,OverflowError) as exc:
            raise RigError('SCENE3D_GEOMETRY','Malformed generated OBJ: '+str(exc),stage='scene3d-generator') from exc
        result[n['id']]=dict(vertices=mesh.vertices,triangles=mesh.triangles)
    return result
