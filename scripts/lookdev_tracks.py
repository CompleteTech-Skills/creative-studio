"""Bounded integer-frame look animation using native rig interpolation semantics.

Values are authored in scene-linear units. Discrete switches are stepped;
quaternion tracks use the established rig slerp/cubic evaluator. Evaluation is
stateless and suitable for random access/resume. It never mutates a base shot.
"""
from copy import deepcopy
import math
from lookdev_color import refresh_state_color
from lookdev_contracts import canonical_bytes, content_hash
from rig_errors import finite_json, require
from rig_animation import evaluate_track as native_track

MAX_FRAME=10_000_000


def validate_track(value):
    require(isinstance(value,dict) and set(value)=={'property','interpolation','keys'},'LOOKDEV_TRACK','Invalid track fields.')
    require(value['property'] in ('scalar','vector','color','quaternion','discrete'),'LOOKDEV_TRACK','Unknown value semantic.')
    require(value['interpolation'] in ('step','linear','smooth','cubic'),'LOOKDEV_TRACK','Unsupported interpolation.')
    if value['property']=='discrete':
        require(value['interpolation']=='step','LOOKDEV_TRACK','Discrete switches must be stepped.')
    keys=value['keys']
    require(isinstance(keys,list) and 0<len(keys)<=10000,'LOOKDEV_TRACK','Unbounded key count.')
    previous=-1;dimension=None
    for key in keys:
        expected={'frame','value','in_tangent','out_tangent'} if value['interpolation']=='cubic' else {'frame','value'}
        require(isinstance(key,dict) and set(key)==expected and type(key['frame']) is int and
                previous<key['frame']<=MAX_FRAME,'LOOKDEV_TRACK','Frames must be increasing bounded integers.')
        previous=key['frame'];sample=key['value'];kind=value['property']
        finite_json(sample)
        if kind=='discrete':
            require(type(sample) in (str,bool) and (not isinstance(sample,str) or len(sample)<=128),
                    'LOOKDEV_TRACK','Invalid discrete value.')
        elif kind=='scalar':
            require(type(sample) in (int,float) and math.isfinite(sample),'LOOKDEV_TRACK','Invalid scalar.')
        else:
            require(isinstance(sample,list) and 2<=len(sample)<=4 and all(type(x) in (int,float) and math.isfinite(x) for x in sample),
                    'LOOKDEV_TRACK','Invalid vector.')
            if dimension is None:dimension=len(sample)
            require(len(sample)==dimension,'LOOKDEV_TRACK','Track dimensions differ.')
            if kind=='color':require(len(sample) in (3,4) and all(x>=0 for x in sample) and (len(sample)==3 or sample[3]<=1),'LOOKDEV_TRACK','Colors must be nonnegative scene-linear RGB with bounded alpha.')
            if kind=='quaternion':
                require(len(sample)==4 and abs(sum(x*x for x in sample)-1)<1e-5,'LOOKDEV_TRACK','Expected normalized XYZW quaternion.')
        if value['interpolation']=='cubic':
            for tangent in (key['in_tangent'],key['out_tangent']):
                require((kind=='scalar' and type(tangent) in (int,float) and math.isfinite(tangent)) or
                        (kind!='scalar' and isinstance(tangent,list) and len(tangent)==len(sample) and
                         all(type(x) in (int,float) and math.isfinite(x) for x in tangent)),
                        'LOOKDEV_TRACK','Cubic derivatives must match value dimensions in units per frame.')
    return deepcopy(value)


def _validate_frame(frame):
    require(type(frame) is int and 0<=frame<=MAX_FRAME,"LOOKDEV_TRACK","Expected bounded integer frame.")


def evaluate_track(track, frame):
    _validate_frame(frame)
    return _sample_track(validate_track(track), frame)


def _sample_track(track, frame):
    keys=track['keys']
    if frame<=keys[0]['frame']:return deepcopy(keys[0]['value'])
    if frame>=keys[-1]['frame']:return deepcopy(keys[-1]['value'])
    if track['interpolation']=='step':
        return deepcopy(next(key['value'] for key in reversed(keys) if key['frame']<=frame))
    kind=track['property'];times=[k['frame'] for k in keys];values=[k['value'] for k in keys]
    if kind=='scalar':values=[[v] for v in values]
    sample_frame=frame
    if track['interpolation']=='smooth':
        right=next(i for i,t in enumerate(times) if t>frame);left=right-1
        u=(frame-times[left])/(times[right]-times[left]);u=u*u*(3-2*u)
        sample_frame=times[left]+u*(times[right]-times[left])
    native={'times':times,'values':values,'interpolation':'CUBICSPLINE' if track['interpolation']=='cubic' else 'LINEAR',
            'path':'rotation' if kind=='quaternion' else 'translation'}
    if track['interpolation']=='cubic':
        if kind=='quaternion':native['rotation_signs']='authored'
        for name in ('in_tangents','out_tangents'):
            values=[k['in_tangent' if name=='in_tangents' else 'out_tangent'] for k in keys]
            native[name]=[[v] for v in values] if kind=='scalar' else values
    result=native_track(native,sample_frame).tolist()
    finite_json(result)
    if kind=='color':
        require(all(x>=0 for x in result) and (len(result)==3 or result[3]<=1),
                'LOOKDEV_TRACK_RANGE','Authored cubic curve leaves scene-linear RGB/alpha bounds; revise its derivatives.')
    return result[0] if kind=='scalar' else result


def _validate_binding(path, track, authored):
    require(path[0] not in ('schema_version', 'sha256'), 'LOOKDEV_TRACK',
            'Root state metadata is reserved.')
    kind = track['property']
    if kind == 'scalar':
        require(type(authored) in (int, float), 'LOOKDEV_TRACK',
                'Scalar track requires an authored number.')
    elif kind == 'discrete':
        authored_type = type(authored)
        require(authored_type in (str, bool) and
                all(type(key['value']) is authored_type for key in track['keys']),
                'LOOKDEV_TRACK', 'Discrete keys must match the authored Boolean or string type.')
    else:
        dimension = len(track['keys'][0]['value'])
        require(isinstance(authored, (list, tuple)) and len(authored) == dimension and
                all(type(component) in (int, float) for component in authored),
                'LOOKDEV_TRACK', 'Track requires an authored numeric sequence with matching dimensions.')


def evaluate_state(base, tracks, frame, *, locks=()):
    """Tracks address explicit tuples of existing dict keys, never arbitrary code."""
    _validate_frame(frame)
    require(isinstance(base,dict),'LOOKDEV_TRACK','Expected authored state.')
    require(isinstance(tracks,list) and len(tracks)<=1024,'LOOKDEV_TRACK','Unbounded track collection.')
    require(isinstance(locks,(list,tuple)) and all(isinstance(p,(list,tuple)) and all(isinstance(k,str) for k in p) for p in locks),
            'LOOKDEV_TRACK','Expected explicit continuity-lock paths.')
    finite_json(base)
    has_digest='sha256' in base
    if has_digest:
        require(base['sha256']==content_hash({k:v for k,v in base.items() if k!='sha256'}),'LOOKDEV_TRACK','Authored state changed.')
    for lock in locks:
        target = base
        require(lock, 'LOOKDEV_TRACK', 'Empty continuity lock.')
        for part in lock:
            require(isinstance(target, dict) and part in target, 'LOOKDEV_TRACK', 'Unknown continuity lock.')
            target = target[part]
    result=deepcopy(base);occupied=set()
    for entry in tracks:
        require(isinstance(entry,dict) and set(entry)=={'path','track'},'LOOKDEV_TRACK','Invalid binding.')
        path=entry['path']
        require(isinstance(path,list) and 1<=len(path)<=8 and all(isinstance(k,str) and 0<len(k)<=128 for k in path),
                'LOOKDEV_TRACK','Invalid property path.')
        key=tuple(path)
        require(key not in occupied and not any(key[:len(old)]==old or old[:len(key)]==key for old in occupied),
                'LOOKDEV_TRACK','Duplicate or overlapping track binding.')
        occupied.add(key);target=result
        for part in path[:-1]:
            require(isinstance(target.get(part), dict), "LOOKDEV_TRACK", "Unknown authored path.")
            # A deep copy still shares repeated dictionaries between slots.
            target[part] = target[part].copy()
            target = target[part]
        require(isinstance(target,dict) and path[-1] in target,'LOOKDEV_TRACK','Unknown authored property.')
        authored = target[path[-1]]
        track = validate_track(entry['track'])
        value = _sample_track(track, frame)
        locked = any(tuple(p) == key[:len(p)] or key == tuple(p[:len(key)]) for p in locks)
        if locked:
            require(canonical_bytes(value) == canonical_bytes(authored),
                    "LOOKDEV_CONTINUITY_LOCK", "Animated property violates continuity lock.")
        _validate_binding(key, track, authored)
        if not locked:
            target[path[-1]] = tuple(value) if isinstance(authored, tuple) else value
    refresh_state_color(base, result, digest_locked=any(tuple(p) == ("color", "sha256") for p in locks))
    finite_json(result)
    if has_digest:
        result["sha256"] = content_hash({k:v for k,v in result.items() if k != "sha256"})
        if any(tuple(p) == ("sha256",) for p in locks):
            require(result["sha256"] == base["sha256"], "LOOKDEV_CONTINUITY_LOCK",
                    "Animated property violates the state digest lock.")
    return result
