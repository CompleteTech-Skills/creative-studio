"""Render a PCM WAV waveform to aligned SVG and PNG review sheets.

``render(path, beats=..., shots=..., fps=Fraction(24), width=..., height=...)``
returns (UTF-8 SVG bytes, PNG bytes). Beat times and (time, name) shot
boundaries are in seconds; Fraction values preserve exact rational timing.
All channels contribute to each column's minimum and maximum. The ruler's
frame labels round the exact frame position to the nearest integer.
"""
from fractions import Fraction
from html import escape
from itertools import islice
import io
import math
import wave

from PIL import Image, ImageDraw

MAX_AUDIO_BYTES = 32 * 1024 * 1024
MAX_FRAMES = 4_000_000
MAX_MARKERS = 10_000
MAX_PIXELS = 4_000_000
WAVE_COLOR = (29, 78, 137)
BEAT_COLOR = (206, 106, 26)
SHOT_COLOR = (177, 39, 52)


def _fraction(value):
    try:
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError('time must be finite')
            value = str(value)
        return Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError('expected a finite rational number') from exc


def _read_pcm(path):
    try:
        with wave.open(str(path), 'rb') as source:
            channels = source.getnchannels()
            size = source.getsampwidth()
            rate = source.getframerate()
            frames = source.getnframes()
            if (source.getcomptype() != 'NONE' or not 1 <= channels <= 8 or
                    size not in (1, 2, 3, 4) or not 1 <= rate <= 384000 or
                    not 1 <= frames <= MAX_FRAMES or frames * channels * size > MAX_AUDIO_BYTES):
                raise ValueError('unsupported or oversized PCM WAV')
            raw = source.readframes(frames)
            if len(raw) != frames * channels * size:
                raise ValueError('truncated PCM WAV')
    except (wave.Error, EOFError) as exc:
        raise ValueError('invalid PCM WAV') from exc
    return raw, frames, channels, size, rate


def _markers(values, duration, shots=False):
    values = list(islice(iter(values), MAX_MARKERS + 1))
    if len(values) > MAX_MARKERS:
        raise ValueError('too many markers')
    result = []
    for item in values:
        if shots:
            try:
                time, name = item
            except (TypeError, ValueError) as exc:
                raise ValueError('shots must contain (time, name) pairs') from exc
            if (not isinstance(name, str) or len(name) > 256 or
                    any(not (c in '\t\n\r' or 0x20 <= ord(c) <= 0xD7FF or
                             0xE000 <= ord(c) <= 0xFFFD or 0x10000 <= ord(c) <= 0x10FFFF)
                        for c in name)):
                raise ValueError('invalid shot name')
        else:
            time, name = item, None
        time = _fraction(time)
        if not 0 <= time <= duration:
            raise ValueError('marker outside audio')
        result.append((time, name))
    return result


def render(path, *, beats=(), shots=(), fps=Fraction(24), width=1000, height=240):
    """Return deterministic SVG and PNG bytes for a bounded PCM WAV file."""
    if (type(width) is not int or type(height) is not int or
            not 200 <= width <= 4096 or not 160 <= height <= 2048 or width * height > MAX_PIXELS):
        raise ValueError('canvas dimensions exceed limits')
    fps = _fraction(fps)
    if fps <= 0 or fps > 1000:
        raise ValueError('fps must be positive and at most 1000')
    raw, frames, channels, size, rate = _read_pcm(path)
    duration = Fraction(frames, rate)
    beats = _markers(beats, duration)
    shots = _markers(shots, duration, shots=True)
    left, right = 40, width - 40
    center = (90 + height - 40) // 2
    amplitude = center - 90
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                f'<rect width="{width}" height="{height}" fill="white"/>']

    def line(kind, x, y1, y2, color):
        draw.line((x, y1, x, y2), fill=color)
        color_hex = '#%02x%02x%02x' % color
        cap = ' stroke-linecap="square"' if y1 == y2 else ''
        elements.append(f'<line class="{kind}" x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="{color_hex}"{cap}/>')

    def text(x, y, value):
        draw.text((x, y), value, fill=(0, 0, 0))
        elements.append(f'<text x="{x}" y="{y + 10}" font-size="10">{escape(value)}</text>')

    def shot_label(x, value):
        # Keep labels on one line, truncate to the canvas, and use the same
        # measured width to place the SVG and raster text.
        value = ' '.join(value.split())

        def text_width(label):
            box = draw.textbbox((0, 0), label)
            return max(0, box[2]) - min(0, box[0])

        if text_width(value) > width:
            while value and text_width(value + '...') > width:
                value = value[:-1]
            value += '...'
        length = text_width(value)
        start = max(0, min(x, width - length))
        draw.text((start, 24), value, fill=(0, 0, 0))
        if value:
            elements.append(f'<text class="shot-label" x="{start}" y="34" font-size="10" '
                            f'textLength="{length}" lengthAdjust="spacingAndGlyphs">{escape(value)}</text>')

    def xpos(time):
        return left + round(time * (right - left) / duration)

    # Assign each sample to its nearest pixel; min/max keeps even isolated peaks.
    columns = {}
    step = size * channels
    scale = 1 << (size * 8 - 1)
    for frame in range(frames):
        x = left + round(Fraction(frame * (right - left), frames))
        low, high = columns.get(x, (scale, -scale))
        base = frame * step
        for channel in range(channels):
            offset = base + channel * size
            value = int.from_bytes(raw[offset:offset + size], 'little', signed=size != 1)
            if size == 1:
                value -= 128
            low, high = min(low, value), max(high, value)
        columns[x] = (low, high)
    for x, (low, high) in sorted(columns.items()):
        line('wave', x, center - round(high * amplitude / scale),
             center - round(low * amplitude / scale), WAVE_COLOR)
    for time, _ in beats:
        line('beat', xpos(time), 50, 65, BEAT_COLOR)
    for time, name in shots:
        x = xpos(time)
        line('shot', x, 70, 85, SHOT_COLOR)
        shot_label(x, name)
    for time in (Fraction(0), duration):
        x = xpos(time)
        text(max(0, x - (40 if time else 0)), height - 35, f'{float(time):.3f} s')
        text(max(0, x - (40 if time else 0)), height - 20, f'{round(time * fps)} frames')
    elements.append('</svg>')
    output = io.BytesIO()
    image.save(output, format='PNG', optimize=False)
    return '\n'.join(elements).encode('utf-8'), output.getvalue()
