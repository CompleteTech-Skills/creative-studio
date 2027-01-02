"""Bounded structural contracts for mesh repair requests and reports."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from rig_errors import MAX_JSON_BYTES, RigError, finite_json, portable_name, read_json, require
SPEC='mesh-repair-spec.schema.json'; REPORT='mesh-repair-report.schema.json'
MAX_OPERATIONS=16; MAX_VERTICES=1_000_000; MAX_TRIANGLES=2_000_000; MAX_VOXELS=64_000_000; MAX_FILE_BYTES=256*1024**2

def _obj(p): return dict(type='object',properties=p,required=list(p),additionalProperties=False)
def _int(a,b): return dict(type='integer',minimum=a,maximum=b)
def _num(a,b): return dict(type='number',minimum=a,maximum=b)
def _file(): return _obj(dict(path=dict(type='string',minLength=1,maxLength=1024),bytes=_int(1,MAX_FILE_BYTES),sha256=dict(type='string',pattern=r'^[0-9a-f]{64}(?![\s\S])')))
def schemas():
    op=dict(oneOf=[_obj(dict(type=dict(const='fill_holes'),max_hole_edges=_int(3,100000))),_obj(dict(type=dict(const='fix_non_manifold'),split_vertices=dict(type='boolean'),split_edges=dict(type='boolean'))),_obj(dict(type=dict(const='decimate_preserve_uv'),target_ratio=_num(.01,1),uv_seam_pins=dict(type='boolean'),crease_angle_degrees=_num(0,180))),_obj(dict(type=dict(const='voxel_remesh'),voxel_size=dict(type='number',exclusiveMinimum=0,maximum=1e6),grid_dimensions=dict(type='array',items=_int(1,1000000),minItems=3,maxItems=3))),_obj(dict(type=dict(const='feature_diag'),max_features=_int(1,100000),crease_angle_degrees=_num(0,180)))])
    spec=_obj(dict(schema_version=dict(type='integer',const=1),kind=dict(const='mesh-repair-spec'),mesh=_file(),budgets=_obj(dict(max_vertices=_int(3,MAX_VERTICES),max_triangles=_int(1,MAX_TRIANGLES),max_voxels=_int(1,MAX_VOXELS))),tolerances=_obj(dict(position=dict(type='number',exclusiveMinimum=0,maximum=1e6),angle_degrees=_num(0,180))),operations=dict(type='array',items=op,minItems=1,maxItems=MAX_OPERATIONS)))
    metric=_obj(dict(open_boundary_loops=_int(0,10**9),nonmanifold_edges=_int(0,10**9),pinch_vertices=_int(0,10**9),degenerate_slivers=_int(0,10**9),euler_characteristic=dict(type='integer',minimum=-10**9,maximum=10**9)))
    report=_obj(dict(schema_version=dict(type='integer',const=1),kind=dict(const='mesh-repair-report'),mesh=_file(),pre=metric,post=metric,volume_delta=_num(-1e12,1e12)))
    for name,s in ((SPEC,spec),(REPORT,report)):
        s['$schema']='https://json-schema.org/draft/2020-12/schema'; s['title']=name.removesuffix('.schema.json')
    return {SPEC:spec,REPORT:report}
def _structural(doc,name):
    finite_json(doc)
    try: from jsonschema import Draft202012Validator
    except ImportError as e: raise RigError('MESH_REPAIR_DEPENDENCY','Install requirements-rig-test.txt for contract validation.') from e
    err=next(Draft202012Validator(schemas()[name]).iter_errors(doc),None)
    if err: raise RigError('MESH_REPAIR_SCHEMA',err.message[:1024],asset='/'+'/'.join(map(str,err.absolute_path)))
    size=0
    for chunk in json.JSONEncoder(ensure_ascii=True,allow_nan=False,separators=(',',':')).iterencode(doc):
        size+=len(chunk.encode('ascii')); require(size<=MAX_JSON_BYTES,'MESH_REPAIR_LIMIT','Contract JSON exceeds metadata byte budget.')
def validate_spec(doc,root=None,*,verify_bytes=True):
    _structural(doc,SPEC)
    saw_voxel_remesh=False
    for i,op in enumerate(doc['operations']):
        kind=op['type']
        require(not (saw_voxel_remesh and kind=='fill_holes'),'MESH_REPAIR_SEQUENCE',
                'fill_holes cannot follow voxel_remesh.',asset=f'/operations/{i}/type')
        if kind=='voxel_remesh': saw_voxel_remesh=True
        if kind=='voxel_remesh':
            dims=op['grid_dimensions']
            require(dims[0]*dims[1]*dims[2]<=min(doc['budgets']['max_voxels'],MAX_VOXELS),
                    'MESH_REPAIR_BUDGET','Voxel grid product exceeds voxel budget.',
                    asset=f'/operations/{i}/grid_dimensions')
    _check_file(doc['mesh'],root,verify_bytes); return doc
def validate_report(doc,root=None,*,verify_bytes=True):
    _structural(doc,REPORT); _check_file(doc['mesh'],root,verify_bytes); return doc
def _check_file(ref,root,verify):
    try: relative=portable_name(ref['path'])
    except (ValueError,TypeError) as e: raise RigError('MESH_REPAIR_PATH','Referenced file path must be portable and relative.',asset='/mesh/path') from e
    require(relative==ref['path'],'MESH_REPAIR_PATH','Referenced file path is noncanonical.',asset='/mesh/path')
    if not verify: return
    require(root is not None,'MESH_REPAIR_REFERENCE','Byte verification requires a reference root.',asset='/mesh')
    try: base=Path(root).resolve(strict=True)
    except (OSError,RuntimeError) as e: raise RigError('MESH_REPAIR_REFERENCE','Reference root is unavailable.',asset='/mesh') from e
    require(base.is_dir(),'MESH_REPAIR_REFERENCE','Reference root must be a directory.',asset='/mesh')
    target=base
    parts=relative.split('/')
    for index,part in enumerate(parts):
        target=target/part
        try: mode=target.lstat().st_mode
        except OSError as e: raise RigError('MESH_REPAIR_REFERENCE','Referenced path component is missing.',asset='/mesh/path') from e
        require(not target.is_symlink(),'MESH_REPAIR_REFERENCE','Referenced path contains a symlink.',asset='/mesh/path')
        if index < len(parts)-1:
            require(target.is_dir(),'MESH_REPAIR_REFERENCE','Referenced path parent is not a directory.',asset='/mesh/path')
    require(target.is_file(),'MESH_REPAIR_REFERENCE','Referenced file is not regular.',asset='/mesh/path')
    try:
        with target.open('rb') as stream:
            digest=hashlib.sha256(); total=0
            while True:
                chunk=stream.read(64*1024)
                if not chunk: break
                total+=len(chunk)
                require(total<=ref['bytes'] and total<=MAX_FILE_BYTES,'MESH_REPAIR_REFERENCE','Referenced file exceeds declared byte size.',asset='/mesh/bytes')
                digest.update(chunk)
    except OSError as e: raise RigError('MESH_REPAIR_REFERENCE','Could not read referenced file.',asset='/mesh/path') from e
    require(total==ref['bytes'],'MESH_REPAIR_REFERENCE','Referenced file byte count differs.',asset='/mesh/bytes')
    require(digest.hexdigest()==ref['sha256'],'MESH_REPAIR_REFERENCE','Referenced file hash differs.',asset='/mesh/sha256')
def validate_file(path,structural_only=False):
    """Load and validate a spec or report relative to its containing directory."""
    path=Path(path)
    try: doc=read_json(path)
    except OSError as exc:
        raise RigError('MESH_REPAIR_JSON','Could not read contract JSON.') from exc
    validator=validate_spec if isinstance(doc,dict) and doc.get('kind')=='mesh-repair-spec' else validate_report
    return validator(doc,path.parent,verify_bytes=not structural_only)
