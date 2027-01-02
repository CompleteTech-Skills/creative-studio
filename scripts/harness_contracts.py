"""Lightweight PCB assembly and wire harness v1 document contracts."""
from copy import deepcopy
from functools import lru_cache
import math

from rig_errors import RigError, finite_json

PCB = 'pcb-assembly-spec'
HARNESS = 'wire-harness-spec'


def _obj(props):
    return {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}


def _arr(item, lo=0, hi=4096):
    return {'type': 'array', 'items': item, 'minItems': lo, 'maxItems': hi}


@lru_cache(maxsize=1)
def _defs():
    text = {'type': 'string', 'minLength': 1, 'maxLength': 128}
    pos = {'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1000}
    nonneg = {'type': 'number', 'minimum': 0, 'maximum': 1000}
    num = {'type': 'number', 'minimum': -10000, 'maximum': 10000}
    p2, p3 = _arr(num, 2, 2), _arr(num, 3, 3)
    pin = _obj({'id': text})
    pose = _obj({'translation_world_m': p3, 'rotation_xyzw': _arr({'type':'number','minimum':-1,'maximum':1},4,4)})
    board = _obj({'id': text, 'outline_local_m': _arr(p2,3,4096), 'thickness_m': pos,
                  'mounting_holes': _arr(_obj({'id':text,'position_local_m':p2,'diameter_m':pos}),0,1024),
                  'components': _arr(_obj({'id':text,'footprint_local_m':p2,'height_min_m':nonneg,'height_max_m':pos}),0,4096)})
    connector = _obj({'id':text,'board_id':text,'pose':pose,'pins':_arr(pin,1,256)})
    sink = _obj({'id':text,'board_id':text,'width_m':pos,'length_m':pos,'base_thickness_m':pos,
                 'fin_height_m':pos,'fin_thickness_m':pos,'fin_count':{'type':'integer','minimum':1,'maximum':4096}})
    pcb = _obj({'schema_version':{'type':'integer','const':1},'kind':{'const':PCB},
                'coordinate_system':{'const':'canonical_world_m:+Y_up,+Z_forward'},
                'boards':_arr(board,1,256),'connectors':_arr(connector,0,1024),'heat_sinks':_arr(sink,0,1024)})
    endpoint = _obj({'connector_id':text,'pin_id':text})
    guide = _obj({'kind':{'enum':['clip','grommet']},'position_world_m':p3,
                  'ring_inner_diameter_m':pos,'ring_outer_diameter_m':pos})
    wire = _obj({'id':text,'from':endpoint,'to':endpoint,'awg':{'type':'integer','minimum':14,'maximum':30},
                 'outer_diameter_m':pos,'bend_radius_m':pos,'slack_factor':{'type':'number','minimum':1,'maximum':100},
                 'color':text,'guides':_arr(guide,0,1024)})
    harness = _obj({'schema_version':{'type':'integer','const':1},'kind':{'const':HARNESS},'wires':_arr(wire,1,16384)})
    return {PCB:pcb,HARNESS:harness}


def schemas():
    """Return fresh independent Draft 2020-12 schemas."""
    return {k+'.schema.json': {'$schema':'https://json-schema.org/draft/2020-12/schema',
            'title':'Hatch '+k+' v1', **deepcopy(v)} for k,v in _defs().items()}


def _fail(code, message, path='/'):
    raise RigError('HARNESS_'+code, message, stage='harness', asset=path)


def _schema(value, kind):
    try:
        from jsonschema import Draft202012Validator, validators
    except ImportError as exc:
        raise RigError('HARNESS_DEPENDENCY','Install requirements-rig.txt for contract validation.',stage='harness') from exc
    tc=Draft202012Validator.TYPE_CHECKER.redefine('integer',lambda checker,item:type(item) is int)
    err=next(validators.extend(Draft202012Validator,type_checker=tc)(schemas()[kind+'.schema.json']).iter_errors(value),None)
    if err is not None:
        _fail('SCHEMA','Invalid '+kind+' document.','/'+ '/'.join(map(str,err.absolute_path)))


def _unique(rows, label, path):
    if len({row['id'] for row in rows}) != len(rows): _fail('DUPLICATE_ID',label+' identifiers must be unique.',path)


def validate_contract(value):
    """Validate one document and its local geometric and range constraints."""
    finite_json(value)
    kind=value.get('kind') if isinstance(value,dict) else None
    if kind not in (PCB,HARNESS): _fail('KIND','Expected pcb-assembly-spec or wire-harness-spec.','/kind')
    _schema(value,kind)
    if kind==PCB:
        for key in ('boards','connectors','heat_sinks'): _unique(value[key],key,'/'+key)
        boards={b['id'] for b in value['boards']}
        for bi,b in enumerate(value['boards']):
            p=b['outline_local_m']; area=sum(p[i][0]*p[(i+1)%len(p)][1]-p[(i+1)%len(p)][0]*p[i][1] for i in range(len(p)))
            if (len({tuple(x) for x in p})<3 or any(p[i]==p[(i+1)%len(p)] for i in range(len(p)))
                    or abs(area)<=1e-18):
                _fail('OUTLINE','Board outline must enclose nonzero area without zero-length edges.',f'/boards/{bi}/outline_local_m')
            for key in ('mounting_holes','components'): _unique(b[key],key,f'/boards/{bi}/{key}')
            for ci,c in enumerate(b['components']):
                if c['height_min_m']>c['height_max_m']: _fail('RANGE','Component height minimum exceeds maximum.',f'/boards/{bi}/components/{ci}')
        for i,c in enumerate(value['connectors']):
            if c['board_id'] not in boards: _fail('BOARD_REF','Connector references an absent board.',f'/connectors/{i}/board_id')
            _unique(c['pins'],'Pin',f'/connectors/{i}/pins')
            q=c['pose']['rotation_xyzw']
            if abs(math.hypot(*q)-1)>1e-6: _fail('POSE','Connector rotation must be a unit quaternion.',f'/connectors/{i}/pose/rotation_xyzw')
        for i,s in enumerate(value['heat_sinks']):
            if s['board_id'] not in boards: _fail('BOARD_REF','Heat sink references an absent board.',f'/heat_sinks/{i}/board_id')
            if s['fin_count']*s['fin_thickness_m']>=s['width_m']: _fail('RANGE','Heat sink fins do not fit its width.',f'/heat_sinks/{i}')
        return value
    _unique(value['wires'],'Wire','/wires')
    for i,w in enumerate(value['wires']):
        if w['bend_radius_m']<4*w['outer_diameter_m']: _fail('BEND_RADIUS','Bend radius must be at least four outer diameters.',f'/wires/{i}/bend_radius_m')
        if w['from']==w['to']: _fail('ENDPOINT','Wire endpoints must be distinct.',f'/wires/{i}')
        for j,g in enumerate(w['guides']):
            if g['ring_inner_diameter_m']>=g['ring_outer_diameter_m']: _fail('RANGE','Guide outer diameter must exceed inner diameter.',f'/wires/{i}/guides/{j}')
    return value


def validate_pair(pcb, harness):
    """Validate paired records and resolve each endpoint to a unique board pin."""
    validate_contract(pcb); validate_contract(harness)
    if pcb['kind']!=PCB or harness['kind']!=HARNESS: _fail('KIND','Expected a PCB and harness pair.')
    conns={}
    for i,c in enumerate(pcb['connectors']):
        conns[c['id']]={p['id'] for p in c['pins']}
    used=set()
    for i,w in enumerate(harness['wires']):
        for side in ('from','to'):
            e=w[side]; cid=e['connector_id']; pid=e['pin_id']
            if cid not in conns: _fail('CONNECTOR_REF','Wire references an unknown connector.',f'/wires/{i}/{side}/connector_id')
            if pid not in conns[cid]: _fail('PIN_REF','Wire references an unknown pin.',f'/wires/{i}/{side}/pin_id')
            if (cid,pid) in used: _fail('DUPLICATE_PIN','A connector pin may be assigned once.',f'/wires/{i}/{side}')
            used.add((cid,pid))
    return harness
