"""Bounded deterministic transcript-to-viseme alignment.

This is not speech recognition. A small documented grapheme fallback and
explicit ARPAbet subset map text to the rig's existing broad viseme vocabulary.
Cues are confined to measured speech windows, so words never animate silence.
"""
from __future__ import annotations

from collections.abc import Mapping, Set
from fractions import Fraction
import re
import unicodedata

from rig_facial import VISEMES

# For a rounded 5 ms PCM block of b >= 1 samples, rate <= 200*b + 100
# <= 300*b. In 120 seconds there are at most 36,000 blocks, and separate
# speech windows require at least one inactive block between them.
_MAX_SPEECH_WINDOWS = 18_000

_ARPA = {
    'P': 'PP', 'B': 'PP', 'M': 'PP', 'F': 'FF', 'V': 'FF',
    'TH': 'TH', 'DH': 'TH', 'T': 'DD', 'D': 'DD', 'N': 'nn', 'L': 'nn',
    'K': 'kk', 'G': 'kk', 'NG': 'nn', 'CH': 'CH', 'JH': 'CH',
    'SH': 'SS', 'ZH': 'SS', 'S': 'SS', 'Z': 'SS', 'R': 'RR', 'ER': 'RR',
    'AA': 'aa', 'AE': 'aa', 'AH': 'aa', 'AO': 'oh', 'AW': 'ou', 'AY': 'aa',
    'EH': 'E', 'EY': 'E', 'IH': 'ih', 'IY': 'ih', 'OW': 'oh', 'OY': 'oh',
    'UH': 'ou', 'UW': 'ou', 'W': 'ou', 'Y': 'ih', 'HH': 'aa',
}
_ARPA_VOWELS = ('AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW')
_ARPA.update({phone + stress: _ARPA[phone] for phone in _ARPA_VOWELS for stress in '012'})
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
# Keep internal apostrophes so each word is validated as a whole.
_TOKEN = re.compile(r"\[[^\]]*\]|[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)


def _tokens(transcript):
    text = unicodedata.normalize('NFC', transcript)
    # Python's \w excludes marks that remain after normalization. Treat each
    # as one word character for matching, then validate the original spelling.
    masked = ''.join('x' if unicodedata.category(c).startswith('M') else c for c in text)
    for match in _TOKEN.finditer(masked):
        yield text[match.start():match.end()]


def _phones(token):
    bracketed = token.startswith('[') and token.endswith(']')
    body = token[1:-1] if bracketed else token.replace('’', "'")
    words = body.split()
    if any(not word.isascii() for word in words):
        return []
    symbols = [word.upper() for word in words]
    if symbols and all(symbol in _ARPA for symbol in symbols):
        return [_ARPA[symbol] for symbol in symbols]
    text = body.lower().replace("'", '')
    if bracketed or not text.isalpha():
        return []
    result, index = [], 0
    while index < len(text):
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


def align_transcript(transcript, duration, speech_windows, *, _sample_rate=None):
    """Return ordered timed viseme cues and explanations.

    ``speech_windows`` is an ordered iterable of at most 18,000 nonoverlapping
    ``(start, end)`` pairs in seconds. Supported tokens are distributed in order
    across windows in proportion to their duration. A phone whose midpoint
    falls exactly on a boundary in active time goes to the following window.
    Explicit ARPAbet can be written in brackets (``[B AE1 T]``) or as
    space-separated phone symbols (``B AE1 T``).
    Vowels accept one optional stress digit (0, 1 or 2).
    The returned cue dictionaries contain ``start``, ``end`` and ``viseme``.
    Malformed arguments raise ``ValueError``; unsupported tokens are omitted and
    explained in the second returned list. Empty windows never produce cues.
    """
    if not isinstance(transcript, str) or len(transcript) > 4096:
        raise ValueError('transcript must be text of at most 4096 characters')
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 0 < duration <= 120:
        raise ValueError('duration must be finite and in (0, 120]')
    if not transcript.strip():
        raise ValueError('transcript must contain at least one token')
    if isinstance(speech_windows, (str, bytes, bytearray, Mapping, Set)):
        raise ValueError('speech windows must be an ordered iterable of pairs')
    try:
        pairs = iter(speech_windows)
    except TypeError:
        raise ValueError('speech windows must be an ordered iterable of pairs') from None
    windows, previous = [], 0.0
    for pair in pairs:
        if len(windows) >= _MAX_SPEECH_WINDOWS:
            raise ValueError(f'at most {_MAX_SPEECH_WINDOWS} speech windows are supported')
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError('speech windows must be (start, end) pairs')
        start, end = pair
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in pair):
            raise ValueError('speech window times must be finite numbers')
        if not previous <= start < end <= duration:
            raise ValueError('speech windows must be ordered, nonoverlapping, and within duration')
        windows.append((float(start), float(end)))
        previous = end
    diagnostics, slots = [], []
    for token in _tokens(transcript):
        phones = _phones(token)
        if phones:
            slots.extend(phones)
        else:
            diagnostics.append(f'Unsupported token {token!r}; no viseme cue was created.')
    if not windows:
        if slots:
            diagnostics.append('Transcript was supplied, but measured audio contains no speech windows; no cues were created.')
        return [], diagnostics
    if not slots:
        return [], diagnostics
    # Recover integer PCM offsets before subtraction. For caller-supplied
    # seconds, sum the decimal timestamps exactly to avoid boundary drift.
    if _sample_rate is not None:
        spans = [round(end * _sample_rate) - round(start * _sample_rate) for start, end in windows]
    else:
        spans = [Fraction(str(end)) - Fraction(str(start)) for start, end in windows]
    total_duration = sum(spans)
    # Cross-multiply so division cannot round a midpoint into the prior window.
    cues = []
    elapsed = 0
    index = 0
    for (start, end), span in zip(windows, spans):
        elapsed += span
        boundary = 2 * len(slots) * elapsed
        first = index
        while index < len(slots) and (2 * index + 1) * total_duration < boundary:
            index += 1
        count = index - first
        if not count:
            continue
        width = (end - start) / count
        for offset in range(count):
            cues.append({'start': start + width * offset,
                         'end': end if offset == count - 1 else start + width * (offset + 1),
                         'viseme': slots[first + offset]})
        if index == len(slots):
            break
    return cues, diagnostics
