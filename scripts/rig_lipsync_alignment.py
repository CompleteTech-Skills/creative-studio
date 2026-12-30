"""Bounded deterministic transcript-to-viseme alignment.

This is not speech recognition. A small documented grapheme fallback and
explicit ARPAbet subset map text to the rig's existing broad viseme vocabulary.
Cues are confined to measured speech windows, so words never animate silence.
"""
from __future__ import annotations

import math
import re
import unicodedata

from rig_facial import VISEMES

_ARPA = {
    'P': 'PP', 'B': 'PP', 'M': 'PP', 'F': 'FF', 'V': 'FF',
    'TH': 'TH', 'DH': 'TH', 'T': 'DD', 'D': 'DD', 'N': 'nn', 'L': 'nn',
    'K': 'kk', 'G': 'kk', 'NG': 'nn', 'CH': 'CH', 'JH': 'CH',
    'SH': 'SS', 'ZH': 'SS', 'S': 'SS', 'Z': 'SS', 'R': 'RR', 'ER': 'RR',
    'AA': 'aa', 'AE': 'aa', 'AH': 'aa', 'AO': 'oh', 'AW': 'ou', 'AY': 'aa',
    'EH': 'E', 'EY': 'E', 'IH': 'ih', 'IY': 'ih', 'OW': 'oh', 'OY': 'oh',
    'UH': 'ou', 'UW': 'ou', 'W': 'ou', 'Y': 'ih', 'HH': 'aa',
}
assert set(_ARPA.values()) <= set(VISEMES)

# Longest spelling rules, followed by single-letter fallback. These are broad,
# explicitly approximate English rules; silent letters and exceptions are not
# inferred. Unknown punctuation is ignored, while unsupported bracketed phones
# are reported by the caller-visible diagnostics.
_MULTI = (('tion', ('SS', 'aa', 'nn')), ('sion', ('SS', 'aa', 'nn')),
          ('ch', ('CH',)), ('sh', ('SS',)), ('th', ('TH',)), ('ph', ('FF',)),
          ('ng', ('nn',)), ('ee', ('ih',)), ('ea', ('ih',)), ('oo', ('ou',)),
          ('ou', ('ou',)), ('ow', ('oh',)), ('ai', ('aa',)), ('ay', ('aa',)),
          ('oa', ('oh',)), ('oi', ('oh',)), ('oy', ('oh',)))
_CHAR = dict(zip('aeiou', ('aa', 'E', 'ih', 'oh', 'ou')))
_CHAR.update(dict.fromkeys('bpm', 'PP'))
_CHAR.update(dict.fromkeys('fv', 'FF'))
_CHAR.update(dict.fromkeys('td', 'DD'))
_CHAR.update(dict.fromkeys('nl', 'nn'))
_CHAR.update(dict.fromkeys('kcgq', 'kk'))
_CHAR.update(dict.fromkeys('szx', 'SS'))
_CHAR.update({'j': 'CH', 'h': 'aa', 'r': 'RR', 'w': 'ou', 'y': 'ih'})
_TOKEN = re.compile(r"\[[^\]]*\]|[^\W\d_]+(?:'[^\W\d_]+)?|[^\w\s]", re.UNICODE)


def _phones(token):
    bracketed = token.startswith('[') and token.endswith(']')
    body = token[1:-1] if bracketed else token
    symbols = body.upper().split()
    if bracketed or (len(symbols) == 1 and re.fullmatch(r'[A-Z]+[012]?', symbols[0])):
        if symbols and all(re.fullmatch(r'[A-Z]+[012]?', s) and s.rstrip('012') in _ARPA for s in symbols):
            return [_ARPA[s.rstrip('012')] for s in symbols]
        if bracketed:
            return []
    text = body.lower().replace("'", '')
    result, index = [], 0
    while index < len(text):
        if not text[index].isalpha():
            index += 1
            continue
        for spelling, mapped in _MULTI:
            if text.startswith(spelling, index):
                result.extend(mapped)
                index += len(spelling)
                break
        else:
            if text[index] in _CHAR:
                result.append(_CHAR[text[index]])
            index += 1
    return result


def align_transcript(transcript, duration, speech_windows):
    """Return ordered timed viseme cues and explanations.

    ``speech_windows`` is a sequence of measured, nonoverlapping ``(start,end)``
    second pairs. Supported text tokens are distributed in order across those
    windows in proportion to their duration. Explicit ARPAbet can be written
    bracketed (``[B AE1 T]``) or as space-separated phone symbols (``M AA P``).
    The returned cue dictionaries contain ``start``, ``end`` and ``viseme``.
    Malformed arguments raise ``ValueError``; unsupported tokens are omitted and
    explained in the second returned list. Empty windows never produce cues.
    """
    if not isinstance(transcript, str) or len(transcript) > 4096:
        raise ValueError('transcript must be text of at most 4096 characters')
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 0 < duration <= 120:
        raise ValueError('duration must be finite and in (0, 120]')
    if not transcript.strip():
        raise ValueError('transcript must contain at least one token')
    windows, previous = [], 0.0
    for pair in speech_windows:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError('speech windows must be (start, end) pairs')
        start, end = pair
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in pair):
            raise ValueError('speech window times must be finite numbers')
        if start < previous or start < 0 or end <= start or end > duration:
            raise ValueError('speech windows must be ordered, nonoverlapping, and within duration')
        windows.append((float(start), float(end)))
        previous = end
    diagnostics, slots = [], []
    # Normalize decomposed accents so a letter and its combining mark remain
    # together in the token and can be reported as one unsupported word.
    for token in _TOKEN.findall(unicodedata.normalize('NFC', transcript)):
        if not any(char.isalpha() for char in token):
            continue
        phones = _phones(token)
        letters = token.lower().replace("'", '')
        if phones and (token.startswith('[') or all(char.isascii() and char.isalpha() for char in letters)):
            slots.extend(phones)
        else:
            diagnostics.append(f'Unsupported token {token!r}; no viseme cue was created.')
    if not windows:
        if slots:
            diagnostics.append('Transcript was supplied, but measured audio contains no speech windows; no cues were created.')
        return [], diagnostics
    if not slots:
        return [], diagnostics
    total_duration = sum(end - start for start, end in windows)
    # Assign each phone by the midpoint of its proportional slot in cumulative
    # active time. This permits more windows than phones without creating an
    # empty-window division, while preserving the order of both windows and cues.
    grouped = [[] for _ in windows]
    for index, phone in enumerate(slots):
        position = (index + .5) * total_duration / len(slots)
        elapsed = 0.0
        for wi, (start, end) in enumerate(windows):
            span = end - start
            if position < elapsed + span or wi == len(windows) - 1:
                grouped[wi].append(phone)
                break
            elapsed += span
    cues = []
    for (start, end), phones in zip(windows, grouped):
        if not phones:
            continue
        width = (end - start) / len(phones)
        for offset, phone in enumerate(phones):
            cues.append({'start': start + width * offset,
                         'end': end if offset == len(phones) - 1 else start + width * (offset + 1),
                         'viseme': phone})
    return cues, diagnostics
