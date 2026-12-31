"""Offline bundle data for reviewing a 2D atlas beside its native rig."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from PIL import Image

from profile_spec import parse_profile_bytes
from rig_errors import require
from rig_models import load_rig, rig_signature
from atomic_publish import _rename_no_replace


_STUDIO_REVIEW_ASSETS = Path(__file__).resolve().parents[1] / 'assets' / 'studio-unified-review'


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _rig_digest(root: Path) -> str:
    """Identify every regular rig artifact by relative name and file digest."""
    entries = []
    for path in sorted(root.rglob('*')):
        require(not path.is_symlink(), 'UNIFIED_REVIEW_RIG', 'Rig artifact may not contain symbolic links.')
        if path.is_file():
            entries.append((path.relative_to(root).as_posix(), _digest(path)))
    return hashlib.sha256(json.dumps(entries, separators=(',', ':')).encode()).hexdigest()


def create_unified_review(profile_path, atlas_path, rig_root, state_to_clip, destination):
    """Create a fresh, portable atlas-and-rig review bundle.

    `state_to_clip` explicitly binds every profile state to one existing native
    clip. The two state records remain pending in the resulting manifest.
    """
    profile_path = Path(profile_path).resolve()
    atlas_path = Path(atlas_path).resolve()
    rig_root = Path(rig_root).resolve()
    destination = Path(destination).absolute()
    require(isinstance(state_to_clip, dict), 'UNIFIED_REVIEW_MAPPING', 'Provide an explicit state-to-clip mapping.')
    try:
        profile_bytes = profile_path.read_bytes()
        profile = parse_profile_bytes(profile_bytes)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError('Invalid unified review profile.') from error
    rig = load_rig(rig_root)
    states = profile['states']
    state_names = [state['id'] for state in states]
    require(set(state_to_clip) == set(state_names) and len(state_to_clip) == len(states),
            'UNIFIED_REVIEW_MAPPING', 'Map every profile state exactly once; extra or missing mappings are ambiguous.')
    require(all(isinstance(name, str) and isinstance(clip, str) and clip in rig.clips
                for name, clip in state_to_clip.items()), 'UNIFIED_REVIEW_CLIP', 'Every state must map to a known rig clip.')
    with Image.open(atlas_path) as image:
        image.load()
        layout = profile['layout']
        require(image.size == (layout['width'], layout['height']), 'UNIFIED_REVIEW_ATLAS',
                'Atlas dimensions must match the validated profile layout.')
        width, height = image.size
    cells = []
    for state in states:
        row = state_names.index(state['id'])
        rects = []
        for frame in range(state['frames']):
            x = frame * profile['layout']['cell_width']
            y = row * profile['layout']['cell_height']
            w, h = profile['layout']['cell_width'], profile['layout']['cell_height']
            require(x >= 0 and y >= 0 and x + w <= width and y + h <= height,
                    'UNIFIED_REVIEW_CROP', 'Profile cell crop extends beyond the atlas.')
            rects.append(dict(x=x, y=y, width=w, height=h))
        playback = state.get('playback', {})
        mode = playback.get('mode', 'loop')
        cells.append(dict(state=state['id'], clip=state_to_clip[state['id']], cells=rects,
                          durations_ms=list(state['durations']), mode=mode,
                          loop=(mode == 'loop'), hold_frame=playback.get('hold_frame', 0),
                          status='pending'))

    require(not destination.exists(), 'UNIFIED_REVIEW_EXISTS', 'Use a new review destination.')
    review_assets = {}
    for name in ('index.html', 'sync.js'):
        source = _STUDIO_REVIEW_ASSETS / name
        require(source.is_file() and not source.is_symlink(), 'UNIFIED_REVIEW_ASSETS',
                'The unified review page assets are missing or invalid.')
        review_assets[name] = source
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.unified-review-', dir=destination.parent))
    atlas_name = 'atlas' + (atlas_path.suffix.lower() or '.png')
    try:
        shutil.copy2(atlas_path, stage / atlas_name)
        (stage / 'profile.json').write_bytes(profile_bytes)
        shutil.copytree(rig_root, stage / 'rig', symlinks=True)
        from rig_viewer import create_review_ui
        create_review_ui(rig, stage / 'review-ui', clip_aliases={state['id']: state_to_clip[state['id']] for state in states})
        for name, source in review_assets.items():
            shutil.copy2(source, stage / name)
        doc = dict(schema_version=1, assets=dict(atlas=atlas_name, profile='profile.json', rig='rig',
                      sha256=dict(atlas=_digest(stage / atlas_name), profile=_digest(stage / 'profile.json'),
                                  rig=_rig_digest(stage / 'rig'))), states=cells,
                   state_status={state['id']: 'pending' for state in states})
        (stage / 'review.json').write_text(json.dumps(doc, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        _rename_no_replace(stage, destination)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return dict(path=str(destination / 'review.json'), destination=str(destination), status='pending')
