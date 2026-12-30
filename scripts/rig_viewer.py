"""Portable offline Three.js rig inspection bundle; serve only on localhost."""
from pathlib import Path
import hashlib
import math
import numbers
import os
import shutil
import io
import wave
from rig_errors import atomic_json, require
from rig_gltf import export_gltf
from rig_models import rig_signature


_VIEWER_ASSETS = Path(__file__).resolve().parents[1]/'assets/rig-viewer'
_FACIAL_AUDIO_NAME = 'facial-preview.wav'
_FACIAL_AUDIO_MAX_BYTES = 32 * 1024 * 1024


def review_ui_complete(destination: Path) -> bool:
    """Check generated files, shared assets and the retained viewer's own modules."""
    if not all((destination/name).is_file() for name in ('character.glb', 'review.json', 'viewer.js')):
        return False
    # Top-level helper modules are imported directly by viewer.js. Standalone
    # tools and modules introduced in later viewers need not be present.
    try:
        entry = (destination/'viewer.js').read_bytes()
        import json
        review = json.loads((destination/'review.json').read_text(encoding='utf-8'))
    except OSError:
        return False
    except (UnicodeError, ValueError):
        return False
    facial = review.get('facial_preview') if isinstance(review, dict) else None
    if isinstance(facial, dict) and facial.get('audio') is not None:
        audio = facial['audio']
        if not isinstance(audio, dict) or audio.get('file') != _FACIAL_AUDIO_NAME or not (destination/_FACIAL_AUDIO_NAME).is_file():
            return False
    for asset in _VIEWER_ASSETS.rglob('*'):
        if asset.parent == _VIEWER_ASSETS and asset.name.startswith('viewer-') and asset.suffix == '.js':
            if asset.name.encode('utf-8') not in entry:
                continue
        if asset.is_file() and not (destination/asset.relative_to(_VIEWER_ASSETS)).is_file():
            return False
    return True


def _prepare_facial_preview(rig, preview):
    if preview is None:
        return None, None
    require(isinstance(preview, dict), 'RIG_VIEWER_FACIAL_PREVIEW', 'Facial preview must be an object.')
    clip_id = preview.get('clip_id')
    require(isinstance(clip_id, str) and clip_id in rig.clips,
            'RIG_VIEWER_FACIAL_CLIP', 'Facial preview must identify an exact native clip in the current rig.')
    clip = rig.clips[clip_id]
    pinned = {item['id']: item for item in rig.manifest['animations']}
    require(clip_id in pinned and clip.get('id') == clip_id and clip.get('version') == pinned[clip_id]['version']
            and clip.get('rig_id') == rig.manifest['id'] and clip.get('skeleton_version') == rig.skeleton['version'],
            'RIG_VIEWER_FACIAL_CLIP', 'Facial preview clip must match the current pinned rig and skeleton versions.')
    raw_duration = preview.get('duration')
    require(isinstance(raw_duration, numbers.Real) and not isinstance(raw_duration, bool),
            'RIG_VIEWER_FACIAL_DURATION', 'Facial preview duration must be numeric.')
    duration = float(raw_duration)
    clip_duration = float(clip['duration'])
    require(math.isfinite(duration) and math.isfinite(clip_duration) and abs(duration-clip_duration) <= 1e-7,
            'RIG_VIEWER_FACIAL_DURATION', 'Facial preview duration must match its native clip.')
    meshes = {mesh.id: mesh for mesh in rig.geometry.meshes}
    intervals = preview.get('visemes')
    require(isinstance(intervals, list) and len(intervals) <= 4096,
            'RIG_VIEWER_FACIAL_INTERVALS', 'Facial preview visemes must be a bounded list.')
    checked, previous_start = [], -math.inf
    for item in intervals:
        require(isinstance(item, dict), 'RIG_VIEWER_FACIAL_INTERVALS', 'Each viseme interval must be an object.')
        raw_start, raw_end = item.get('start'), item.get('end')
        require(isinstance(raw_start, numbers.Real) and not isinstance(raw_start, bool)
                and isinstance(raw_end, numbers.Real) and not isinstance(raw_end, bool),
                'RIG_VIEWER_FACIAL_INTERVALS', 'Viseme interval times must be numeric.')
        start, end = float(raw_start), float(raw_end)
        mesh_id, morph = item.get('mesh_id'), item.get('morph')
        require(math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration and start >= previous_start,
                'RIG_VIEWER_FACIAL_INTERVALS', 'Viseme intervals must be finite, ordered, and within the clip duration.')
        require(isinstance(mesh_id, str) and mesh_id in meshes and isinstance(morph, str) and morph in meshes[mesh_id].morphs,
                'RIG_VIEWER_FACIAL_REFERENCE', 'Viseme intervals must reference an existing rig mesh and morph.')
        checked.append(dict(start=start, end=end, mesh_id=mesh_id, morph=morph)); previous_start = start
    audio_path, audio_bytes, audio = preview.get('audio_path'), None, None
    if audio_path is not None:
        try:
            path = Path(audio_path)
            require(path.suffix.lower() == '.wav',
                    'RIG_VIEWER_FACIAL_AUDIO', 'Facial preview audio must be a local WAV file.')
            with path.open('rb') as handle:
                require(os.fstat(handle.fileno()).st_size <= _FACIAL_AUDIO_MAX_BYTES,
                        'RIG_VIEWER_FACIAL_AUDIO', 'Facial preview WAV exceeds the size limit.')
                audio_bytes = handle.read(_FACIAL_AUDIO_MAX_BYTES + 1)
            require(len(audio_bytes) <= _FACIAL_AUDIO_MAX_BYTES,
                    'RIG_VIEWER_FACIAL_AUDIO', 'Facial preview WAV exceeds the size limit.')
            with wave.open(io.BytesIO(audio_bytes), 'rb') as source:
                channels, width, rate, frames, compression = (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getnframes(), source.getcomptype())
                require(channels in (1, 2) and width in (1, 2, 3, 4) and rate > 0 and frames > 0 and compression == 'NONE',
                        'RIG_VIEWER_FACIAL_AUDIO', 'Facial preview audio must be uncompressed PCM WAV with supported channels and samples.')
                data = source.readframes(frames)
                frame_bytes = frames * channels * width
                require(source._data_chunk.chunksize == frame_bytes and len(data) == frame_bytes
                        and source.readframes(1) == b'',
                        'RIG_VIEWER_FACIAL_AUDIO', 'Facial preview WAV frame data is incomplete.')
        except (OSError, EOFError, TypeError, ValueError, wave.Error):
            require(False, 'RIG_VIEWER_FACIAL_AUDIO', 'Facial preview audio must be a complete readable PCM WAV.')
        audio = dict(file=_FACIAL_AUDIO_NAME, sha256=hashlib.sha256(audio_bytes).hexdigest(), frames=frames,
                     sample_rate=rate, channels=channels, sample_width=width)
    metadata = dict(clip_id=clip_id, duration=duration, visemes=checked)
    if audio is not None: metadata['audio'] = audio
    return metadata, audio_bytes


def create_review_ui(rig,destination,*,clip_aliases=None,reduced_motion_clip=None,facial_preview=None):
    facial, facial_audio = _prepare_facial_preview(rig, facial_preview)
    aliases={} if clip_aliases is None else clip_aliases
    require(isinstance(aliases,dict) and len(aliases)<=256 and all(
        isinstance(name,str) and 0<len(name)<=128 and isinstance(target,str) and target in rig.clips
        and (name not in rig.clips or name==target) for name,target in aliases.items()),
        'RIG_VIEWER_CLIP_ALIAS','Clip aliases must bind exact current native clip IDs without shadowing them.')
    try:
        for name in aliases:name.encode('utf-8')
    except UnicodeError:
        require(False,'RIG_VIEWER_CLIP_ALIAS','Clip labels must use valid Unicode scalar values.')
    reduced=aliases.get('neutral','neutral' if 'neutral' in rig.clips else None) if reduced_motion_clip is None else reduced_motion_clip
    require(reduced is None or isinstance(reduced,str) and reduced in rig.clips,
            'RIG_VIEWER_REDUCED_CLIP','Reduced-motion clip must belong to the current rig; absent clips use its rest pose.')
    pinned={a['id']:a for a in rig.manifest['animations']}
    for target in set(aliases.values())|({reduced} if reduced is not None else set()):
        clip=rig.clips[target]
        require(target in pinned and clip['id']==target and clip['version']==pinned[target]['version']
                and clip['rig_id']==rig.manifest['id'] and clip['skeleton_version']==rig.skeleton['version'],
                'RIG_VIEWER_CLIP_VERSION','Clip labels must refer to the current rig and pinned clip/skeleton versions.')
    require(all(w.indices.shape[1]<=4 for w in rig.weights.values()),'RIG_VIEWER_INFLUENCES',
            'The pinned Three.js viewer supports four influences; use an eight-influence-capable external consumer for that profile.')
    destination=Path(destination).absolute();require(not destination.exists(),'RIG_VIEWER_EXISTS','Use a new review destination.')
    shutil.copytree(_VIEWER_ASSETS,destination)
    export_gltf(rig,destination/'character.glb')
    if facial_audio is not None:
        (destination/_FACIAL_AUDIO_NAME).write_bytes(facial_audio)
    review = dict(schema_version=1,rig_sha256=rig_signature(rig.manifest),rig=rig.manifest,clips=rig.clips,
                  clip_aliases=dict(aliases),reduced_motion_clip=reduced)
    if facial is not None:
        review['facial_preview'] = facial
    atomic_json(destination/'review.json', review)
    return dict(path=str(destination/'index.html'),serve=f'python -m http.server 8765 --bind 127.0.0.1 --directory {destination}',
                url='http://127.0.0.1:8765/',offline=True,review_status=rig.manifest['review']['status'])
