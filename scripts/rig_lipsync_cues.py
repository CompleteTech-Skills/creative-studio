"""Bounded JSON reader for explicit timed viseme cues."""
from __future__ import annotations

import math
import os
import stat

from rig_errors import RigError, decode_json, require
from rig_facial import VISEMES

MAX_CUE_BYTES = 1024 * 1024
MAX_CUES = 10_000
_CUE_KEYS = frozenset(('start', 'end', 'viseme'))


def read_cues_json(path) -> list[dict]:
    """Read and validate explicit timed viseme cues from a bounded JSON file.

    Returns an ordered list of ``{'start': float, 'end': float, 'viseme': str}``
    dicts without checking against an audio recording duration; the caller must
    still enforce ``end <= duration`` against the actual PCM WAV length.
    """
    try:
        with open(path, 'rb') as handle:
            info = os.fstat(handle.fileno())
            require(stat.S_ISREG(info.st_mode),
                    'RIG_LIPSYNC_CUES', 'Cue input must be a regular JSON file.')
            raw = handle.read(MAX_CUE_BYTES + 1)
    except RigError:
        raise
    except OSError as exc:
        reason = os.strerror(exc.errno) if exc.errno is not None else 'I/O error'
        raise RigError('RIG_LIPSYNC_CUES', 'Cannot read cue JSON: ' + reason) from None

    require(len(raw) <= MAX_CUE_BYTES,
            'RIG_LIPSYNC_CUES', f'Cue JSON exceeds the {MAX_CUE_BYTES}-byte limit.')
    data = decode_json(raw, max_bytes=MAX_CUE_BYTES)
    require(isinstance(data, list),
            'RIG_LIPSYNC_CUES', 'Cue JSON must be an array of {start, end, viseme} objects.')
    require(len(data) <= MAX_CUES,
            'RIG_LIPSYNC_CUES', f'Cue list exceeds the {MAX_CUES}-cue limit.')

    validated: list[dict] = []
    previous_end = 0.0
    for cue in data:
        require(isinstance(cue, dict) and set(cue) == _CUE_KEYS,
                'RIG_LIPSYNC_CUES', 'Each cue must have exact keys: start, end, viseme.')
        start, end, viseme = cue['start'], cue['end'], cue['viseme']
        require(type(start) in (int, float) and type(end) in (int, float)
                and math.isfinite(start) and math.isfinite(end),
                'RIG_LIPSYNC_CUES', 'Cue start and end times must be finite numbers.')
        require(0 <= start < end,
                'RIG_LIPSYNC_CUES', 'Each cue must satisfy 0 <= start < end.')
        require(isinstance(viseme, str) and viseme in VISEMES,
                'RIG_LIPSYNC_CUES', 'Cue references an unknown viseme symbol.')
        require(not validated or start >= previous_end,
                'RIG_LIPSYNC_CUES', 'Timed cues must be ordered and non-overlapping.')
        validated.append({'start': float(start), 'end': float(end), 'viseme': viseme})
        previous_end = float(end)
    return validated
