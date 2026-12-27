#!/usr/bin/env python3
"""Export SRT and WebVTT captions from the dialogue of a 2D production project.

Cue times come from the authored integer frames and the rational frame rate, on
the same timeline as the rendered frames and audio.wav. 3D silent video has no
dialogue and is not covered here.
"""
from __future__ import annotations

import argparse
from contextlib import suppress
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata
import warnings

from atomic_publish import _rename_no_replace
from rig_errors import RigError, require

# Overlapping lines are repeated in every cue they span, so bound the result, not only the input.
MAX_CAPTION_CHARACTERS = 4 * 1024 * 1024
# SubRip has no escape syntax: players read <...> and {...} as styling, so use lookalikes.
_SRT_TEXT = str.maketrans({'<': '\u2039', '>': '\u203a', '{': '(', '}': ')'})
_VTT_TEXT = str.maketrans({'&': '&amp;', '<': '&lt;', '>': '&gt;'})

# Unicode Default_Ignorable_Code_Point entries outside categories C and Z, plus the blank Braille cell.
# Preserve them in the output alongside visible text.
_NONVISIBLE = re.compile(r'[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\u2800\u3164'
                         r'\ufe00-\ufe0f\uffa0\U000e0100-\U000e01ef]')


def _production():
    try:
        import production_contracts
        import production_render
    except ImportError:
        pass
    else:
        return production_contracts, production_render
    raise RigError('SUBTITLES_DEPENDENCY', 'Reading a production project needs Pillow.', stage='subtitles',
                   correction='Install the packages in requirements-test.txt and retry.')


def _with_reason(message, error):
    """Use a system error reason without including exception text or filenames."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, OSError) and error.errno in errno.errorcode:
            return f'{message} {os.strerror(error.errno)}.'
        if isinstance(error, RuntimeError) and str(error).startswith('Symlink loop from '):
            # Older pathlib versions use RuntimeError for link loops.
            return f'{message} Symbolic link loop.'
        error = error.__cause__
    return message


def _plain(text, asset):
    """One visible line: a line break or blank line inside a cue would end it early."""
    kinds = {character: unicodedata.category(character) for character in set(text)}
    require('Cs' not in kinds.values(), 'SUBTITLES_TEXT', 'Caption text contains an unpaired surrogate.',
            asset=asset, stage='subtitles')
    # Keep other spaces: a no-break or ideographic space is part of the authored line.
    spaced = ''.join(' ' if kinds[item] in ('Cc', 'Zl', 'Zp') else item for item in text)
    result = re.sub(' {2,}', ' ', spaced).strip(' ')
    require(any(unicodedata.category(item)[0] not in 'CZ' and not _NONVISIBLE.fullmatch(item) for item in result),
            'SUBTITLES_TEXT', 'A dialogue line or speaker name has no visible text.', asset=asset, stage='subtitles')
    return result


def dialogue_cues(bundle, *, scene_id=None, shot_id=None, include_unattributed=False):
    """Return ordered, nonoverlapping cues in frames for one scene or shot of a loaded project.

    Where lines overlap, the interval is split at every start and end, so each
    line stays on screen for exactly its authored frames.
    """
    require((scene_id is None) != (shot_id is None), 'SUBTITLES_TARGET', 'Choose one scene or one shot.',
            stage='subtitles')
    if scene_id is not None:
        shots = next((scene['shots'] for scene in bundle['scenes'] if scene['id'] == scene_id), None)
    else:
        shots = [bundle['shots'][shot_id]] if shot_id in bundle['shots'] else None
    require(shots is not None, 'SUBTITLES_TARGET', 'The project has no scene or shot with that ID.',
            stage='subtitles', correction='List the IDs with production.py validate.')
    cues, lines, unattributed, muted, offset, size = [], 0, 0, 0, 0, 0
    for shot in shots:
        speakers = {instance['id']: bundle['characters'][instance['character']]['name']
                    for instance in shot['instances']}
        active = []
        for audio in shot['audio']:
            asset = shot['id'] + '/' + audio['id']
            start, duration = audio['start_frame'], audio['duration_frames']
            require(type(start) is int and type(duration) is int and start >= 0 and duration > 0 and
                    start + duration <= shot['duration_frames'], 'SUBTITLES_TIMING',
                    'A dialogue line needs a positive duration inside its shot.', asset=asset, stage='subtitles')
            if audio['speaker'] is None and not include_unattributed:
                unattributed += 1
            elif audio['gain'] == 0:
                muted += 1
            else:
                text = _plain(audio['text'], asset)
                if audio['speaker'] is not None:
                    text = _plain(speakers[audio['speaker']], asset) + ': ' + text
                active.append((start, start + duration, text))
        lines += len(active)
        active.sort(key=lambda line: line[0])  # Stable: lines that start together keep their authored order.
        edges = sorted({edge for line in active for edge in line[:2]})
        for start, end in zip(edges, edges[1:]):
            visible = [text for first, last, text in active if first <= start < last]
            size += sum(map(len, visible))
            require(size <= MAX_CAPTION_CHARACTERS, 'SUBTITLES_LIMIT', 'Captions exceed the supported text size.',
                    stage='subtitles', expected=MAX_CAPTION_CHARACTERS)
            if visible:
                cues.append({'start_frame': offset + start, 'end_frame': offset + end, 'lines': visible})
        offset += shot['duration_frames']
    return {'cues': cues, 'frame_count': offset, 'dialogue_lines': lines,
            'omitted_unattributed': unattributed, 'omitted_muted': muted}


def _blocks(cues, fps, separator, escape):
    """Yield (timing line, text) with frame boundaries rounded down to whole milliseconds."""
    _, render = _production()
    try:
        fps = render.fps_fraction(fps)
    except ValueError:
        fps = None
    require(fps is not None, 'SUBTITLES_FPS', 'Captions need the rational frame rate of the project.',
            stage='subtitles')

    def stamp(frame):
        # The cue boundary has to take effect by the frame onset.
        whole_ms = frame * 1000 * fps.denominator // fps.numerator
        seconds, milliseconds = divmod(whole_ms, 1000)
        return f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}{separator}{milliseconds:03d}'

    previous = 0
    for cue in cues:
        start, end = cue['start_frame'], cue['end_frame']
        require(type(start) is int and type(end) is int and previous <= start < end, 'SUBTITLES_TIMING',
                'Cues must have positive durations, in order and without overlap.', stage='subtitles')
        previous = end
        yield stamp(start) + ' --> ' + stamp(end), '\n'.join(line.translate(escape) for line in cue['lines'])


def format_srt(cues, fps):
    return '\n'.join(f'{index}\n{timing}\n{text}\n'
                     for index, (timing, text) in enumerate(_blocks(cues, fps, ',', _SRT_TEXT), 1))


def format_vtt(cues, fps):
    return 'WEBVTT\n' + ''.join(f'\n{timing}\n{text}\n' for timing, text in _blocks(cues, fps, '.', _VTT_TEXT))


def _publish(destination, files):
    """Write both files or neither, and never replace anything."""
    try:
        # Non-strict resolution can erase an invalid file/.. component.
        destination.parent.mkdir(parents=True, exist_ok=True)
        parent = destination.parent.resolve(strict=True)
        temporary = tempfile.TemporaryDirectory(prefix='.hatch-subtitles-', dir=parent)
        try:
            stage = Path(temporary.name) / 'subtitles'
            stage.mkdir()
            for name, payload in files.items():
                (stage / name).write_bytes(payload)
            _rename_no_replace(stage, parent / destination.name)
        finally:
            # The rename commits the export. Cleanup must also preserve any earlier write or rename error.
            with suppress(OSError):
                temporary.cleanup()
    except (OSError, ValueError, RuntimeError) as exc:  # Older Python reports a link loop as RuntimeError.
        message = _with_reason('The caption folder could not be created.', exc)
    else:
        return
    raise RigError('SUBTITLES_OUTPUT', message, stage='subtitles',
                   correction='Choose a new folder in a writable location.')


def export_subtitles(project, destination, *, scene_id=None, shot_id=None, include_unattributed=False):
    """Validate a project and write subtitles.srt and subtitles.vtt into a new folder."""
    destination = Path(destination)
    # The system call that publishes the folder would cut the name off at a NUL.
    require('\0' not in str(destination), 'SUBTITLES_OUTPUT', 'The destination is not a valid folder name.',
            stage='subtitles')
    require(not os.path.lexists(destination), 'SUBTITLES_EXISTS', 'The destination already exists.', stage='subtitles',
            correction='Choose a new folder; existing captions are never replaced.')
    contracts, _ = _production()
    project_error = None
    try:
        # Decoder warnings can print local paths before the CLI's JSON report.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            warnings.simplefilter('error', contracts.Image.DecompressionBombWarning)
            bundle = contracts.load_project(project)
    except Exception as exc:  # A damaged image can raise almost anything from its decoder.
        message = _with_reason('The project could not be read or is not valid.', exc)
        project_error = RigError('SUBTITLES_PROJECT', message, stage='subtitles',
                                 correction='Run production.py validate on the project to see what is wrong.')
    if project_error is not None:
        raise project_error
    result = dialogue_cues(bundle, scene_id=scene_id, shot_id=shot_id, include_unattributed=include_unattributed)
    cues = result.pop('cues')
    # An empty caption file would look like finished captions.
    require(bool(cues), 'SUBTITLES_EMPTY', 'There is no dialogue to caption.', stage='subtitles',
            observed=result, correction='Choose a scene with spoken lines, or add --include-unattributed.')
    fps = bundle['project']['render']['fps']
    files = {'subtitles.srt': format_srt(cues, fps).encode('utf-8'),
             'subtitles.vtt': format_vtt(cues, fps).encode('utf-8')}
    _publish(destination, files)
    scene = next(scene for scene in bundle['scenes'] if scene['id'] == scene_id or
                 any(shot['id'] == shot_id for shot in scene['shots']))
    return {'ok': True, 'project_id': bundle['project']['id'], 'scene_id': scene['id'], 'shot_id': shot_id,
            'scene_sha256': bundle['inventory'][bundle['paths']['scenes'][scene['id']]]['sha256'],
            'fixture': bundle['project']['fixture'], 'fps': fps, **result, 'cues': len(cues),
            'files': [{'path': name, 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)}
                      for name, payload in files.items()],
            'caption_review_performed': False}


class _SubtitleArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # Argparse diagnostics can quote arbitrary arguments, including local paths.
        raise RigError('SUBTITLES_USAGE', 'Invalid arguments for caption export.', stage='subtitles',
                       correction='Run production_subtitles.py --help for usage.')


def main(argv=None):
    parser = _SubtitleArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, help='Project directory or project.json.')
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--scene', help='Caption a whole scene on its assembled timeline.')
    target.add_argument('--shot', help='Caption one shot, starting at its own frame 0.')
    parser.add_argument('--destination', required=True, help='New folder for subtitles.srt and subtitles.vtt.')
    parser.add_argument('--include-unattributed', action='store_true',
                        help='Also caption audio without a speaker, such as narration or sound effects.')
    try:
        args = parser.parse_args(argv)
        result = export_subtitles(args.project, args.destination, scene_id=args.scene, shot_id=args.shot,
                                  include_unattributed=args.include_unattributed)
    except RigError as exc:
        print(json.dumps({'ok': False, 'error': exc.report}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
